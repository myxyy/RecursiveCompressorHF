"""Check whether the frozen copy intervention also transfers to other tasks."""
import argparse
from pathlib import Path

import torch

from exp.ablate_logkv import transfer
from exp.standalone_assoc import bytes_data, bytes_eval, oracle
from exp.sync_logkv.train import digest
from . import copy_eval, factory
from .intervene import change
from .evaluate import generate, store


@torch.inference_mode()
def run(root, task, seed, modes):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    stage = "sync" if task == "selective" else "phase"
    if task == "bytes":
        _, inputs, _ = bytes_data.load()
    elif task != "selective":
        inputs, _ = transfer.examples(task)
    for mode in modes:
        model = factory.load(root, task, mode, seed, stage).cuda().eval()
        run = root/"eval"/f"{task}-{mode}-{seed}"
        run.mkdir(parents=True, exist_ok=True)
        change(model, "both")
        out = dict(task=task, seed=seed, mode=mode, intervention="both",
                   weights_sha256=digest(factory.path(root, task, mode, seed, stage)))
        if task == "bytes":
            scores = bytes_eval.evaluate(model, inputs, "cuda")
            for v in scores.values():
                del v["documents"]
            out["bytes"] = scores
        elif task == "selective":
            answers = {}
            out["copy"] = copy_eval.evaluate(model, "cuda", answers=answers)
            torch.save(answers, run/"adjusted.pt")
            out["answers_sha256"] = digest(run/"adjusted.pt")
        else:
            out["gold"] = oracle.evaluate(model, task, inputs, "cuda")
            if task == "dialogue":
                generate(model, out, inputs, run/"adjusted")
        store(run/"adjusted.json", out)
        print(run.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("tasks", nargs="+", choices=("selective", "dialogue", "pcfg", "bytes"))
    p.add_argument("--modes", nargs="+", default=["h2", "h4"])
    p.add_argument("--root", type=Path, default=factory.ROOT)
    args = p.parse_args()
    for task in args.tasks:
        run(args.root, task, args.seed, args.modes)
