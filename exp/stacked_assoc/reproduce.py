"""Serial replay into a fresh directory, or CPU recount of saved predictions."""
import argparse
from pathlib import Path
import shutil

import torch

from exp.multihead_assoc.audit import TASKS
from . import (bench, calibration, commands, copy_analysis, evaluate, factory, nesting,
               plot, position, report, train)


def summarize(root, dest):
    report.report(root, dest, TASKS)
    commands.run(root, dest, factory.MODES, range(TASKS["dialogue"]))
    copy_analysis.export(root, dest, factory.MODES)
    for artifact in ("nesting.json", "bench.json"):
        file = root / artifact
        if file.exists():
            shutil.copyfile(file, dest / artifact)
    plot.plot(dest)


def replay(root):
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    for task, n in TASKS.items():
        for seed in range(n):
            for mode in factory.MODES:
                train.train(root, task, mode, seed)
                if task == "selective":
                    train.train(root, task, mode, seed, "sync")
                evaluate.evaluate(root, task, mode, seed)
                if task == "selective":
                    position.run(root, mode, seed)
    calibration.run(root, range(TASKS["dialogue"]))
    nesting.run(root, root)
    bench.run(root, root)
    summarize(root, root / "report")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--recount", type=Path, help="Only validate and report existing results here")
    args = p.parse_args()
    if args.recount:
        summarize(args.root, args.recount)
    else:
        replay(args.root)
