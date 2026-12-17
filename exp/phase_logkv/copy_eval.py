"""Replay archived Copying or Selective Copying with streaming slot diagnostics."""
import argparse
import json
from pathlib import Path

import torch

from exp.copying import task as copying
from exp.selective_copying import task as selective
from exp.soft_logkv.selective import (
    BATCH, CHUNK, HORIZONS, M, N, PROBE, address_metrics, inputs, sha, trace_summary,
)


ROOT = Path(__file__).resolve().parents[2] / "doc/experiments/logkv-causal-conv-20260914/results"
ARCHIVES = {key: ROOT / task.TASK_NAME / "digits_final.json"
            for key, task in (("copying", copying), ("selective", selective))}


def archived(task, full=False):
    """Preserve the sample order of each archive, including its variable batch sizes."""
    source = json.loads(ARCHIVES[task].read_text())
    horizons = sorted(map(int, source))
    assert len(horizons) == 41 and set(HORIZONS) <= set(horizons)
    data = {}
    for t in (horizons if full else HORIZONS):
        y, p, memory = (torch.tensor([seq for batch in source[str(t)] for seq in batch[key]])
                        for key in ("target", "positions", "memory"))
        assert y.shape == p.shape == (N, M) and torch.equal(y, memory)
        assert y.min() >= 1 and y.max() < copying.MARKER
        assert p.min() >= 0 and p.max() < copying.seq_len_for(t) - copying.MARKER_LEN
        assert (p[:, 1:] > p[:, :-1]).all()
        if task == "copying":
            assert torch.equal(p, torch.arange(M).expand_as(p))
        data[t] = y, p
    return data


def diagnostics(samples, y):
    """Count unique dominant slots per sequence, ignoring fully gated-off writes."""
    result = address_metrics(samples, y, copying.seq_len_for(PROBE))
    for key in ("writes", "reads"):
        w = samples[key]
        active = w.amax(-1) > 0
        selected = torch.nn.functional.one_hot(w.argmax(-1), w.size(-1)).bool()
        counts = (selected & active.unsqueeze(-1)).any(1).sum(-1)
        result[f"mean_distinct_{key}"] = float(counts.double().mean())
        if key == "writes":
            result["zero_digit_writes"] = int((~active).sum())
            result["gate_digits_bypos"] = w.double().sum(-1).mean(0).tolist()
    return result


def recount(raw, task, full=False):
    """Verify evaluation inputs and recompute all reported metrics on CPU."""
    assert raw["task"] == task and raw["full"] == full
    assert raw["archive_sha256"] == sha(ARCHIVES[task])
    data = archived(task, full)
    assert [item["T"] for item in raw["rows"]] == list(data)
    rows = []
    for item in raw["rows"]:
        t = item["T"]
        y, p = data[t]
        assert torch.equal(item["targets"], y) and torch.equal(item["positions"], p)
        z = item["logits"]
        assert z.shape == (N, M, copying.VOCAB_SIZE) and z.isfinite().all()
        hit = z.argmax(-1).eq(y)
        rows.append(dict(T=t, n=N, exact=int(hit.all(1).sum()),
                         digits=int(hit.sum()), bypos=hit.sum(0).tolist()))
    address = diagnostics(raw["observations"], data[PROBE][0])
    return dict(task=task, full=full, rows=rows, address=address,
                archive_sha256=raw["archive_sha256"], batch=BATCH, chunk=CHUNK)


def destination(run, full):
    return run / ("copy_eval-full" if full else "copy_eval")


def audit(run, full=False):
    """Audit a stored evaluation without reconstructing the model or using a GPU."""
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    run = Path(run)
    folder = destination(run, full)
    saved = json.loads((folder / "summary.json").read_text())
    checkpoint = run / "final.pt"
    path = folder / "predictions.pt"
    assert saved["checkpoint_sha256"] == sha(checkpoint)
    assert saved["raw_sha256"] == sha(path)
    meta = torch.load(checkpoint, weights_only=True, map_location="cpu")["meta"]
    assert saved["train"] == meta
    raw = torch.load(path, weights_only=True, map_location="cpu")
    result = recount(raw, meta["task"], full)
    assert result == saved["result"]
    return result


def stream(model, x, positions, probe, device):
    """Collect the last M aligned logits even if the answer straddles chunks."""
    diag = [] if probe else None
    state, tail = None, []
    for start in range(0, x.size(1), CHUNK):
        block = x[:, start:start + CHUNK]
        logits, state = model.step(block.to(device), state, diag=diag)
        first = max(0, x.size(1) - M - start)
        if first < block.size(1):
            tail.append(logits[:, first:].float().cpu())
    observations = trace_summary(x, positions, diag) if probe else None
    return torch.cat(tail, 1), observations


@torch.inference_mode()
def evaluate(model, task, folder, full=False):
    device = next(model.parameters()).device
    raw = dict(task=task, full=full, archive_sha256=sha(ARCHIVES[task]), rows=[])
    for t, (y, p) in archived(task, full).items():
        answers, probes = [], []
        for y_batch, p_batch in zip(y.split(BATCH), p.split(BATCH)):
            x = inputs(t, y_batch, p_batch)
            z, obs = stream(model, x, p_batch, t == PROBE, device)
            answers.append(z)
            if obs is not None:
                probes.append(obs)
        if probes:
            raw["observations"] = {k: torch.cat([a[k] for a in probes]) for k in probes[0]}
        logits = torch.cat(answers)
        raw["rows"].append(dict(T=t, targets=y, positions=p, logits=logits))
        hit = logits.argmax(-1).eq(y)
        print(task, t, "exact", int(hit.all(1).sum()), "digits", int(hit.sum()), flush=True)
    result = recount(raw, task, full)
    torch.save(raw, folder / "predictions.pt")
    return result


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for evaluation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--full", action="store_true", help="run all 41 archived horizons")
    args = parser.parse_args()
    from .train import load

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    checkpoint = args.run / "final.pt"
    model, meta = load(checkpoint)
    assert meta["task"] in ARCHIVES
    model.cuda().eval()
    folder = destination(args.run, args.full)
    folder.mkdir(exist_ok=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = evaluate(model, meta["task"], folder, args.full)
    record = dict(checkpoint_sha256=sha(checkpoint), train=meta, result=result,
                  raw_sha256=sha(folder / "predictions.pt"))
    (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
