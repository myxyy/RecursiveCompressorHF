"""Replay all independent-clock runs on one GPU into a fresh directory."""
import argparse
from pathlib import Path
import shutil

import torch

from exp.multihead_assoc.audit import TASKS
from . import bench, diagnostics, evaluate, factory, mask, report, tie, train


def replay(root):
    root.mkdir(parents=True, exist_ok=False)
    dest = root / "report"
    torch.set_num_threads(1)
    for task, n in TASKS.items():
        for seed in range(n):
            for mode in factory.MODES:
                train.train(root, task, mode, seed)
                if task == "selective":
                    train.train(root, task, mode, seed, "sync")
                for adjusted in (False, True):
                    evaluate.evaluate(root, task, mode, seed, adjusted)
                tie.run(root, task, mode, seed)
                if task == "selective":
                    mask.run(root, mode, seed)
    bench.run(root)
    report.report(root, dest, TASKS)
    diagnostics.measure(root)
    diagnostics.combine(root, dest)
    shutil.copyfile(root / "bench.json", dest / "bench.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    replay(**vars(p.parse_args()))
