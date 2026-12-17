"""CPU diagnostics of learned, head-specific clocks on matched evaluation inputs."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from exp.ablate_logkv import confirm, transfer
from exp.standalone_assoc import bytes_data
from exp.streaming import in_domain
from exp.sync_logkv.train import digest
from exp.trace_logkv import pcfg_gold
from . import factory


SEEDS = {"dialogue": 4, "selective": 2, "pcfg": 2, "bytes": 2}
METRICS = ("mean_tv", "argmax_disagreement", "write_distance", "read_distance")


def examples(task):
    if task == "bytes":
        # Only input bytes with a following, unpadded target contribute.
        _, valid, _ = bytes_data.load()
        x = valid[:32, :-1].clamp_min(0)
        mask = valid[:32, 1:] != bytes_data.PAD
        return x, mask
    if task == "dialogue":
        x = in_domain.data(task, 8192)[0][0]
    elif task == "pcfg":
        x = pcfg_gold.examples(8192)[0]
    elif task == "selective":
        x = confirm.CASES["many"].examples()[0][:8]
    else:
        raise ValueError(task)
    return x, torch.ones_like(x, dtype=torch.bool)


def _metrics(v, w, r, slots):
    """All valid positions have equal weight, as do unordered head pairs."""
    if v.ndim != 3 or v.size(-1) != 2 or v.size(1) < 2 or not len(v):
        raise ValueError("Expected nonempty [tokens, heads>=2, 2] increments")
    if w.shape != v.shape[:2] or r.shape != w.shape:
        raise ValueError("Clock and velocity layouts differ")
    idle = (1 - v.sum(-1, keepdim=True)).clamp_min(0.)
    probs = torch.cat((v, idle), -1)
    i, j = torch.triu_indices(v.size(1), v.size(1), 1)
    action = probs.argmax(-1)

    def distance(p):
        delta = (p[:, i] - p[:, j] + slots / 2).remainder(slots) - slots / 2
        return float(delta.abs().double().mean())

    return dict(mean_tv=float((probs[:, i] - probs[:, j]).abs().sum(-1).double().mean()/2),
                argmax_disagreement=float((action[:, i] != action[:, j]).double().mean()),
                write_distance=distance(w), read_distance=distance(r),
                mean_actions=probs.double().mean(0).tolist())


@torch.inference_mode()
def evaluate(model, task, data):
    """Compute phases from an empty state per row in one CPU FP32 scan."""
    x, mask = data
    if mask.shape != x.shape or mask.dtype != torch.bool or x.device.type != "cpu":
        raise ValueError("Expected CPU inputs and a Boolean mask of matching shape")
    model.cpu().float().eval()
    z = model.pre(model.emb(x))
    v, w, r = model._positions(z, None)[:3]
    result = _metrics(v[mask], w.squeeze(-1)[mask], r.squeeze(-1)[mask], model.config.slots)
    result["phase_mix"] = model.phase_mix.flatten().tolist()
    if task == "selective":
        result["transition"] = model.transition.tolist()
        # Velocities depend on token embeddings alone. Report all ten IDs to
        # expose differences between individual digits as well as their mean.
        ids = torch.arange(10).view(1, -1)
        result["velocities"] = model.velocities(model.pre(model.emb(ids)))[0].tolist()
        result["by_type"] = {}
        for group, sel in (("blank", x == 0), ("digits", (x > 0) & (x < 9)), ("marker", x == 9)):
            result["by_type"][group] = v[mask & sel].double().mean(0).tolist()
    return result


def report(root, dest, tasks, modes, seeds=None):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    out = dict(data={}, runs={}, summary={})
    for task in tasks:
        x, mask = examples(task)
        out["data"][task] = dict(shape=list(x.shape), count=int(mask.sum()),
                                 input_sha256=transfer.sha(x), mask_sha256=transfer.sha(mask))
        out["summary"][task] = {}
        stage = "sync" if task == "selective" else "phase"
        task_seeds = range(SEEDS[task]) if seeds is None else seeds
        for mode in modes:
            results = []
            for seed in task_seeds:
                path = factory.path(root, task, mode, seed, stage)
                model = factory.load(root, task, mode, seed, stage)
                row = evaluate(model, task, (x, mask))
                row.update(task=task, mode=mode, seed=seed, stage=stage, weights_sha256=digest(path))
                out["runs"][f"{task}-{mode}-{seed}"] = row
                results.append(row)
            stats = {key:mean(row[key] for row in results) for key in METRICS}
            out["summary"][task][mode] = stats
            print(task, mode, stats, flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/"clocks.json").write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--tasks", choices=list(SEEDS), nargs="+", default=list(SEEDS))
    p.add_argument("--modes", choices=factory.MODES, nargs="+", default=factory.MODES)
    p.add_argument("--seeds", type=int, nargs="+")
    report(**vars(p.parse_args()))
