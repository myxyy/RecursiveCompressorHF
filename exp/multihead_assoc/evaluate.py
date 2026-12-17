"""Run paired extrapolation probes on historical or newly trained checkpoints."""
import argparse
import json
from pathlib import Path
import time

import torch

from exp.ablate_logkv import transfer
from exp.soft_logkv import dialogue
from exp.standalone_assoc import bytes_data, bytes_eval, feedback, oracle, paired
from exp.sync_logkv.train import digest
from . import copy_eval, factory, probe


def store(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def generate(model, row, inputs, run):
    run.mkdir(parents=True, exist_ok=True)
    row["paired"] = paired.teacher(model, "cuda")
    row["feedback"] = feedback.evaluate(model, "cuda", max_passes=1200)
    if not row["feedback"]["converged"]:
        raise RuntimeError("Incomplete dialogue")
    row["probe"] = probe.evaluate(model, "cuda", data=inputs)
    archive = run/"held.jsonl"
    tmp = run/"held.tmp"
    with torch.autocast("cuda", dtype=torch.bfloat16):
        row["held"] = dialogue.run_group(model, "cuda", tmp, 60000, 16, None, 4096, 4)
        row["replay"] = dialogue.feedback(model, "cuda", tmp, 16, 4096, 4)
        if row["replay"]["changed"]:
            raise ValueError("Greedy response replay mismatch")
    tmp.replace(archive)
    row["held_sha256"] = digest(archive)


@torch.inference_mode()
def evaluate(root, task, mode, seed, *, data=None):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    stage = "sync" if task == "selective" else "phase"
    weights = factory.path(root, task, mode, seed, stage)
    run = root / "eval" / f"{task}-{mode}-{seed}"
    run.mkdir(parents=True, exist_ok=True)
    model = factory.load(root, task, mode, seed, stage).cuda().eval()
    row = dict(task=task, mode=mode, seed=seed, stage=stage, weights_sha256=digest(weights),
               parameters=sum(p.numel() for p in model.parameters()))
    start = time.perf_counter()
    if task == "selective":
        answers = {}
        row["copy"] = copy_eval.evaluate(model, "cuda", answers=answers)
        if mode != "h1":
            torch.save(answers, run/"answers.pt")
            row["answers_sha256"] = digest(run/"answers.pt")
        row["transition"] = model.transition.tolist()
        if mode == "h1":
            old = copy_eval.archive(seed)
            assert all(row["copy"][k] == v for k, v in old.items())
    elif task == "bytes":
        _, valid, row["data"] = bytes_data.load()
        row["bytes"] = bytes_eval.evaluate(model, valid, "cuda")
    else:
        inputs, row["data"] = data or transfer.examples(task)
        row["gold"] = oracle.evaluate(model, task, inputs, "cuda")
        if task == "dialogue":
            generate(model, row, inputs, run)
    row["seconds"] = time.perf_counter()-start
    store(run/"result.json", row)
    if task == "dialogue":
        print("GET", row["gold"]["32768-65536"]["get_accuracy"],
              row["feedback"]["late"]["exact_accuracy"], row["held"]["accuracy"], flush=True)
    print(run.name, round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("task", choices=("dialogue", "pcfg", "bytes", "selective"))
    p.add_argument("modes", nargs="+")
    p.add_argument("--root", type=Path, default=factory.ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = transfer.examples(args.task) if args.task in ("dialogue", "pcfg") else None
    for mode in args.modes:
        evaluate(args.root, args.task, mode, args.seed, data=data)
