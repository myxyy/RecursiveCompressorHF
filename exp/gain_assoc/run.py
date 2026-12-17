"""Run the study on a fresh root shared by workers. One visible device per worker."""

import argparse
import time
from pathlib import Path

import torch

from exp.multihead_assoc.audit import TASKS
from exp.overwrite_assoc.run import claim

from . import factory, train


def tasks():
    for task in ("bytes", "selective", "dialogue", "pcfg"):
        for seed in range(TASKS[task]):
            for mode in factory.MODES:
                yield "train", task, mode, seed, "phase"
                if task != "selective":
                    yield "eval", task, mode, seed, "phase"
        if task == "selective":
            for stage in ("reuse", "sync"):
                for seed in (0, 1):
                    for mode in factory.MODES:
                        yield "train", task, mode, seed, stage
                        yield "eval", task, mode, seed, stage
    for seed in range(TASKS["dialogue"]):
        for mode in factory.MODES:
            yield "generate", "dialogue", mode, seed, "phase"
    for task in ("bytes", "dialogue", "pcfg", "selective"):
        for mode in factory.MODES:
            for seed in range(TASKS[task]):
                stage = "reuse" if task == "selective" else "phase"
                for setting in ("fixed", "mean", "roll") if mode == "both" else ("fixed",):
                    yield setting, task, mode, seed, stage
    for seed in (0, 1):
        for mode in factory.MODES:
            yield "stability", "selective", mode, seed, "reuse"


def output(root, op, task, mode, seed, stage):
    if op == "train":
        return factory.path(root, task, mode, seed, stage)
    filename = {"eval": "result", "generate": "generation"}.get(op, op)
    return root / "eval" / f"{task}-{mode}-{seed}" / stage / f"{filename}.json"


def execute(root, op, task, mode, seed, stage):
    if op == "train":
        train.train(root, task, mode, seed, stage)
    elif op in ("eval", "generate"):
        from .evaluate import evaluate

        evaluate(root, task, mode, seed, stage=stage, generation=op == "generate")
    elif op == "stability":
        from .diagnose import stability

        stability(root, mode, seed)
    else:
        from .intervene import run

        run(root, task, mode, seed, op)


def worker(root):
    torch.set_num_threads(1)
    (root / "locks").mkdir(exist_ok=True, parents=True)
    jobs = list(tasks())
    while True:
        pending = 0
        for key in jobs:
            op, task, mode, seed, stage = key
            out = output(root, *key)
            if out.exists():
                continue
            pending += 1
            if op != "train" or stage != "phase":
                dep = "phase" if op == "train" else stage
                if not factory.path(root, task, mode, seed, dep).exists():
                    continue
            with claim(root, key) as owner:
                if not owner or out.exists():
                    continue
                t0 = time.monotonic()
                print("START", *key, time.strftime("%T"), flush=True)
                execute(root, *key)
                if not out.is_file():
                    raise RuntimeError(str(out))
                print("DONE", *key, round(time.monotonic() - t0, 2), time.strftime("%T"), flush=True)
                torch.cuda.empty_cache()
                break
        else:
            if not pending:
                return
            time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    worker(**vars(parser.parse_args()))
