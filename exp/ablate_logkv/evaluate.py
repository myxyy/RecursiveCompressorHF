"""Paired tests of removal at inference vs. omission in both training stages."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from exp.sync_logkv import train as adapt
from exp.sync_logkv.confirm import CASES, LONG
from exp.sync_logkv.evaluate import predict
from exp.sync_logkv.stress import Stress, recount
from exp.variable_memory.task import make_batch
from models.ablate_logkv import restrict
from .train import ROOT, restore

CUTS = ("full", "local", "self", "point", "ffn", "first", "second", "norecall")
TRAINED = ("ffn", "local", "bare", "point")
SHORT = {**CASES, "fresh": Stress(6623303, 128, 10, 131, [(10, 0, 0)]*8)}
# Same answer strings for extended Selective and Copying.
EXTENDED = {**LONG, "copying": LONG["single"]}
CHUNK, BATCH = 2048, 16


def examples(name, case):
    if name == "copying":
        x, y = make_batch("copying", 10, case.horizon, 0, case.batch,
                          torch.Generator().manual_seed(case.seed))
        return x, y[:, -10:], torch.arange(x.size(1)-10, x.size(1))
    return case.examples()


def get_model(root, mode, seed, scratch):
    if scratch:
        run = root / f"selective-{mode}-{seed}"/"sync"
        return restore(run), run/"final.pt"
    path = adapt.ROOT / f"margin-visible-{seed}"/"final.pt"
    model, meta = adapt.load(path)
    assert meta["mode"] == "visible" and meta["seed"] == seed
    return restrict(model, mode).eval(), path


def cases_for(mode, scratch):
    return {**SHORT, **EXTENDED} if scratch or mode == "full" else SHORT


def evaluate(root, mode, seed, scratch):
    model, path = get_model(root, mode, seed, scratch)
    name = ("train" if scratch else "cut") + f"-{mode}-{seed}"
    dest = root/"eval"/name
    dest.mkdir(parents=True, exist_ok=False)
    model.cuda()
    cases = cases_for(mode, scratch)
    answers, rows = {}, {}
    for key, case in cases.items():
        x, y, indices = examples(key, case)
        answers[key] = predict(model, x, CHUNK, BATCH).index_select(1, indices)
        rows[key] = recount(case, answers[key], y)
    torch.save(answers, dest/"answers.pt")
    info = dict(mode=mode, seed=seed, scratch=scratch, weights_sha256=adapt.digest(path),
                predictions_sha256=adapt.digest(dest/"answers.pt"), params=sum(
                    p.numel() for p in model.parameters()), cases={k: asdict(v) for k,v in cases.items()},
                chunk=CHUNK, batch=BATCH, rows=rows, path=str(path))
    (dest/"summary.json").write_text(json.dumps(info, indent=2))
    print(name, {k:v["all_exact"] for k,v in rows.items()}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=range(4))
    p.add_argument("--modes", nargs="+")
    opts = p.parse_args()
    for seed in opts.seeds:
        for mode in opts.modes or (TRAINED if opts.scratch else CUTS):
            evaluate(opts.root, mode, seed, opts.scratch)
