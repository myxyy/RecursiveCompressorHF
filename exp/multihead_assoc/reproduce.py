"""Full replay into a new directory. Original one-head archives are required."""
import argparse
from pathlib import Path

import torch

from . import audit, bench, evaluate, factory, intervene, overwrite, report, sensitivity, train


def replay(root):
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    for task, n in audit.TASKS.items():
        for seed in range(n):
            for mode in factory.MODES:
                if mode != "h1":
                    train.train(root, task, mode, seed)
                    if task == "selective":
                        train.train(root, task, mode, seed, "sync")
                evaluate.evaluate(root, task, mode, seed)
                if task == "selective":
                    intervene.run(root, seed, mode)
                    intervene.run(root, seed, mode, "both")
            sensitivity.run(root, task, seed, factory.MODES[1:])
    evaluate.store(root/"overwrite.json", overwrite.run(root))
    bench.run(root)
    report.report(root, root/"report", audit.TASKS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    replay(**vars(p.parse_args()))
