"""Paired reference protocol. Reuse the original full weights. Maximum T=131072."""
import argparse
from pathlib import Path

from . import bench, confirm, evaluate, report, train, transfer


def replay(root):
    root.mkdir(parents=True, exist_ok=False)
    for seed in range(4):
        for mode in evaluate.TRAINED:
            for stage in ("phase", "sync"):
                train.train(mode, seed, stage, root)
            evaluate.evaluate(root, mode, seed, True)
        for mode in evaluate.CUTS:
            evaluate.evaluate(root, mode, seed, False)
        confirm.run(seed, root)
    bench.run(root)
    report.export(root, root/"report")
    for task in ("dialogue", "pcfg"):
        transfer.evaluate(task, transfer.MODES, None, False, root, None, "cuda")
        for seed in range(2):
            train.train("local", seed, "phase", root, task)
        transfer.evaluate(task, ["local"], [0,1], True, root, None, "cuda")
    from .supplement import export
    export(root, root/"report")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="New directory (original baseline checkpoints required)")
    replay(**vars(p.parse_args()))
