"""Paired streaming tests. Existing local and full checkpoints are read-only."""
import argparse
import json
from pathlib import Path

import torch

from exp.ablate_logkv import train as old, transfer
from . import feedback, oracle

ROOT = old.ROOT.parent / "standalone-assoc-20261217"
ORIGINAL = ("bare", "point", "self", "local", "full")


def checkpoint(root, task, mode, seed):
    name = f"{task}-{mode}-{seed}"
    if mode == "full":
        return old.adapt.BASE / f"{task}-contextual-{seed}" / "final.pt"
    return (old.ROOT if mode == "local" else root) / name / "phase" / "final.pt"


def load(path, mode):
    if mode == "full":
        return old.pre.load(path)[0]
    if mode in ORIGINAL:
        return old.restore(path.parent)
    from .train import restore
    return restore(path)


def evaluate(root, seed, task, modes):
    data, info = transfer.examples(task)
    for mode in modes:
        path = checkpoint(root, task, mode, seed)
        model = load(path, mode).cuda().eval()
        result = dict(task=task, mode=mode, seed=seed, model_sha256=old.adapt.digest(path),
                      parameters=sum(p.numel() for p in model.parameters()), data=info)
        result["gold"] = oracle.evaluate(model, task, data, "cuda", immediate=mode.startswith("aligned"))
        if task == "dialogue" and not mode.startswith("aligned"):
            result["feedback"] = feedback.evaluate(model, "cuda", max_passes=1200)
        name = f"{task}-{mode}-{seed}.json"
        (root / name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(name, result["gold"]["32768-65536"].get("get_accuracy",result["gold"]["32768-65536"].get("nll")),
              result.get("feedback", {}).get("late"), flush=True)
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--modes", nargs="+", default=ORIGINAL)
    p.add_argument("--tasks", nargs="+", default=("dialogue", "pcfg"))
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    for task in args.tasks:
        evaluate(args.root, args.seed, task, args.modes)
