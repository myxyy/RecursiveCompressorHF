"""Paired local gain effects on the learned MiniPile trajectory, evaluated on CPU."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from exp.ablate_logkv.transfer import sha
from exp.multihead_assoc.audit import read
from exp.multihead_assoc.evaluate import store
from exp.standalone_assoc import bytes_data

from . import audit, factory, replicates

DEST = Path("doc/experiments/gain-assoc-20261217/usage.json")
SEEDS = (0, 1, *replicates.SEEDS)
DOCUMENTS, WIDTH, BATCH = 32, 512, 4


def _observe(memory, mask, output):
    original = memory.coefficients

    def record(scores, features, advance, amount):
        result = original(scores, features, advance, amount)
        _, write, gate = result
        strength = memory.strength_gain
        focus = memory.focus_gain
        # Evaluate the two alternatives on exactly the scores and gate used by
        # this forward pass. The fixed branch never updates any memory state.
        boosted = gate + (1 - gate) * (advance * strength)
        fixed = gate + (1 - gate) * advance
        total = boosted * amount

        def peak(scale):
            top = (scores * (1 + advance * scale)).topk(memory.config.topk).values
            return top.softmax(-1)[..., :1]

        share, fixed_share = peak(focus), peak(1.0)
        torch.testing.assert_close(total, write.sum(-1, keepdim=True))
        torch.testing.assert_close(total * share, write.amax(-1, keepdim=True))
        delta = share - fixed_share
        stats = {
            "advance": advance,
            "advance_active": advance > 0,
            "amount": amount,
            "gate": gate,
            "gate_boost": boosted - gate,
            "write": total,
            "write_delta": total - fixed * amount,
            "top1_share": share,
            "top1_share_delta": delta,
            "top1_mass": total * share,
            "top1_mass_delta_focus": total * delta,
        }
        output.append(
            {k: v[mask].squeeze(-1).sum(0, dtype=torch.float64) for k, v in stats.items()}
        )
        return result

    return patch.object(memory, "coefficients", record)


def _summary(metrics):
    """Reduce over equal-sized observations. Weight concentrations by write mass."""
    means = {k: float(v.mean()) for k, v in metrics.items()}
    total = means["write"]
    for key, field in (
        ("weighted_top1_share", "top1_mass"),
        ("weighted_top1_share_delta", "top1_mass_delta_focus"),
    ):
        means[key] = means[field] / total if total else None
    return means


@torch.inference_mode()
def measure(model, rows):
    """Rows contain inputs and one extra target byte. Each starts with empty memory."""
    keep = rows[:, 1:] != bytes_data.PAD
    n = int(keep.sum())
    if not n or (keep & (rows[:, :-1] == bytes_data.PAD)).any():
        raise ValueError("Expected nonempty right-padded MiniPile prefixes")
    batches = []
    for batch, mask in zip(rows.split(BATCH), keep.split(BATCH), strict=True):
        observations = []
        with ExitStack() as stack:
            for block in model.blocks:
                stack.enter_context(_observe(block.memory, mask, observations))
            logits, _ = model.step(batch[:, :-1].clamp_min(0))
        if len(observations) != model.depth or not torch.isfinite(logits).all():
            raise ValueError("Invalid forward pass")
        batches.append({k: torch.stack([o[k] for o in observations]) for k in observations[0]})
    metrics = {k: sum(b[k] for b in batches) / n for k in batches[0]}
    for name, values in factory.gains(model).items():
        metrics[name] = torch.tensor(values, dtype=torch.float64)
    return metrics


def _load(root, seed, pool, info):
    if seed not in replicates.SEEDS:
        folder = factory.path(root, "bytes", "both", seed, "phase").parent
        if read(folder / "config.json")["data"] != info:
            raise ValueError("MiniPile input metadata changed")
        model = factory.load(root, "bytes", "both", seed, "phase")
        meta = audit.training(root, "bytes", "both", seed)["phase"]
    else:
        folder = factory.path(root / "replicates", "bytes", "both", seed, "phase").parent
        log = [r for _, _, _, r in replicates._stream(pool, seed) if r]
        model, _, meta = replicates._weights(folder, "both", seed, info, log)
    if factory.gains(model) != meta["gains"]:
        raise ValueError("Checkpoint and training log gains differ")
    return model, meta["weights_sha256"]


def run(root=factory.ROOT, seeds=SEEDS, dest=DEST):
    if not __debug__:
        raise RuntimeError("Enable assertions for checkpoint verification")
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError("Specify distinct available seeds")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    pool, valid, info = bytes_data.load()
    rows = valid[:DOCUMENTS, : WIDTH + 1]
    mask = rows[:, 1:] != bytes_data.PAD
    results, data = [], []
    for seed in seeds:
        model, checksum = _load(Path(root), seed, pool, info)
        m = measure(model, rows)
        heads = [
            {
                "layer": i + 1,
                "head": j + 1,
                **_summary({k: v[i, j] for k, v in m.items()}),
            }
            for i in range(model.depth)
            for j in range(model.heads)
        ]
        data.append(m)
        results.append(
            {"seed": seed, "weights_sha256": checksum, "mean": _summary(m), "heads": heads}
        )
    pooled = {k: torch.stack([m[k] for m in data]) for k in data[0]}
    record = {
        "task": "bytes",
        "mode": "both",
        "stage": "phase",
        "precision": "CPU FP32, FP64 reductions",
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "data": {
            "source": info["source"],
            "validation_sha256": info["validation"]["sha256"],
            "selection": "First validation rows and first nonpadding next-byte targets per row",
            "documents": len(rows),
            "max_targets": WIDTH,
            "batch": BATCH,
            "targets": int(mask.sum()),
            "rows_sha256": sha(rows),
            "target_mask_sha256": sha(mask),
        },
        "comparison": "Learned minus unit gain at identical layer inputs in the learned pass",
        "write_delta": "Write mass per token compared with strength gain set to one",
        "top1_share_delta": "Largest routing weight compared with focus gain set to one, including idle tokens",
        "weighted_top1_share_delta": "Same difference weighted by learned write mass, null for zero mass",
        "mean": _summary(pooled),
        "layers": [
            {"layer": i + 1, **_summary({k: v[:, i] for k, v in pooled.items()})}
            for i in range(model.depth)
        ],
        "runs": results,
    }
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    store(dest, record)
    print(dest, seeds, int(mask.sum()), record["mean"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    run(**vars(parser.parse_args()))
