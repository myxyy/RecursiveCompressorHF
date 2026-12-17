"""Run the paired comparisons. Start one worker per GPU using the same new root."""

import argparse
import fcntl
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from . import factory, train


def tasks():
    modes = factory.MODES
    for seed in (0, 1):
        for mode in modes[1:]:
            yield "train", "selective", mode, seed, "phase"
    for stage in ("sync", "reuse"):
        for seed in (0, 1):
            for mode in modes:
                if mode != "base" or stage == "reuse":
                    yield "train", "selective", mode, seed, stage
    for stage in ("sync", "reuse"):
        for seed in (0, 1):
            for mode in modes:
                yield "eval", "selective", mode, seed, stage
    for task in ("dialogue", "pcfg", "bytes"):
        for seed in range(4 if task == "dialogue" else 2):
            for mode in modes:
                if mode != "base":
                    yield "train", task, mode, seed, "phase"
                yield "eval", task, mode, seed, "phase"
    for seed in range(4):
        for mode in modes:
            yield "generate", "dialogue", mode, seed, "phase"
    for seed in (0, 1):
        for stage in ("sync", "reuse"):
            for mode in modes:
                yield "stability", "selective", mode, seed, stage


def output(root, op, task, mode, seed, stage):
    if op == "train":
        return factory.path(root, task, mode, seed, stage)
    fname = {"eval": "result", "generate": "generation", "stability": "stability"}[op]
    return root / "eval" / f"{task}-{mode}-{seed}" / stage / f"{fname}.json"


@contextmanager
def claim(root, key):
    name = "-".join(map(str, key))
    with (root / "locks" / name).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def execute(root, op, task, mode, seed, stage):
    if op == "train":
        train.train(root, task, mode, seed, stage)
    elif op == "stability":
        import subprocess
        import sys

        subprocess.run(
            [
                sys.executable,
                "-m",
                "exp.overwrite_assoc.stability",
                str(seed),
                mode,
                "--stage",
                stage,
                "--root",
                str(root),
            ],
            check=True,
        )
    else:
        from .evaluate import evaluate

        evaluate(root, task, mode, seed, stage=stage, generation=op == "generate")


def worker(root, control_only=False):
    torch.set_num_threads(1)
    (root / "locks").mkdir(exist_ok=True, parents=True)
    jobs = [key for key in tasks() if not control_only or key[2] == "control"]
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
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    parser.add_argument("--control-only", action="store_true")
    worker(**vars(parser.parse_args()))
