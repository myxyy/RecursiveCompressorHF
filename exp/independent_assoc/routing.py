"""Matched CPU FP32 changes in memory addressing when one clock is broadcast."""
import argparse
from copy import deepcopy
from pathlib import Path
from statistics import mean

import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc.evaluate import store
from exp.streaming import tasks as tokens
from exp.sync_logkv.train import digest
from . import clocks, factory, tie


def _masks(task, x, valid):
    if task != "dialogue":
        return valid, valid
    # Compute across the whole sequence before chunking: GET key, SET key value.
    read, write = torch.zeros_like(valid), torch.zeros_like(valid)
    read[:, 1:] = (x[:, :-1] == tokens.GET) & torch.isin(x[:, 1:], torch.tensor(tokens.KEYS))
    write[:, 2:] = (x[:, :-2] == tokens.SET) & torch.isin(x[:, 2:], torch.tensor(tokens.VALUES))
    return read & valid, write & valid


def _routes(model, x, masks, chunk):
    reads, writes = [], []
    state = None
    for i in range(0, x.size(1), chunk):
        index = slice(i, i + chunk)
        diag = []
        _, state = model.step(x[:, index], state, diag=diag)
        (u, read), = diag
        reads.append(read[masks[0][:, index]])
        writes.append(u[masks[1][:, index]])
    return torch.cat(reads), torch.cat(writes)


def _diff(a, b):
    """Inputs are (read, update) with separate time masks and common head pairs."""
    r, u = a
    s, v = b

    def top(weights):
        peak, index = weights.max(-1)
        return index.masked_fill(peak == 0, -1)

    # Updates include gate strength and do not necessarily sum to one.
    return dict(read_tv=float((r-s).abs().sum(-1).double().mean()/2),
                write_l1=float((u-v).abs().sum(-1).double().mean()),
                read_argmax_change=float((r.argmax(-1) != s.argmax(-1)).double().mean()),
                write_argmax_change=float((top(u) != top(v)).double().mean()))


def _average(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]}


@torch.inference_mode()
def evaluate(model, task, data, chunk=512):
    """Compare the same heads before and after intervention. Never retie a tied copy."""
    model.cpu().float().eval()
    x, valid = data
    masks = _masks(task, x, valid)
    if model.heads < 2 or not all(m.any() for m in masks):
        raise ValueError("Need two or more heads and nonempty read and write positions")
    base = _routes(model, x, masks, chunk)
    i, j = torch.triu_indices(model.heads, model.heads, 1)
    cross = _diff(tuple(t[:, i] for t in base), tuple(t[:, j] for t in base))
    rows = []
    for donor in range(model.heads):
        tied = deepcopy(model)
        tie.tie(tied, donor)
        changed = _routes(tied, x, masks, chunk)
        # The donor is an unchanged internal control. The first layer has no
        # access to the memory output, so the donor's own routes stay identical.
        if not all(torch.equal(a[:, donor], b[:, donor]) for a, b in zip(base, changed, strict=True)):
            raise ValueError("Donor routing changed")
        keep = torch.arange(model.heads) != donor
        other = _diff(tuple(t[:, keep] for t in base), tuple(t[:, keep] for t in changed))
        rows.append(dict(donor=donor, recipients=other, all_heads=_diff(base, changed)))
    return dict(chunk=chunk, read_count=len(base[0]), write_count=len(base[1]),
                across_heads=cross, donors=rows,
                recipients=_average([r["recipients"] for r in rows]),
                all_heads=_average([r["all_heads"] for r in rows]))


def report(root, dest, tasks, modes, seeds=None, threads=2):
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    out = dict(data={}, runs={}, summary={})
    for task in tasks:
        x, valid = clocks.examples(task)
        out["data"][task] = dict(shape=list(x.shape), count=int(valid.sum()),
                                 input_sha256=transfer.sha(x), mask_sha256=transfer.sha(valid))
        out["summary"][task] = {}
        stage = "sync" if task == "selective" else "phase"
        task_seeds = range(clocks.SEEDS[task]) if seeds is None else seeds
        for mode in modes:
            runs = []
            for seed in task_seeds:
                path = factory.path(root, task, mode, seed, stage)
                model = factory.load(root, task, mode, seed, stage)
                row = evaluate(model, task, (x, valid))
                row.update(task=task, mode=mode, seed=seed, stage=stage, weights_sha256=digest(path))
                label = f"{task}-{mode}-{seed}"
                out["runs"][label] = row
                runs.append(row)
                print(label, row["recipients"], flush=True)
            out["summary"][task][mode] = {k:_average([r[k] for r in runs])
                                           for k in ("across_heads", "recipients", "all_heads")}
    dest.mkdir(parents=True, exist_ok=True)
    store(dest/"routing.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--tasks", choices=list(clocks.SEEDS), nargs="+", default=list(clocks.SEEDS))
    p.add_argument("--modes", choices=factory.MODES, nargs="+", default=factory.MODES)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--threads", type=int, default=2)
    report(**vars(p.parse_args()))
