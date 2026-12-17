"""Replay on one GPU into a fresh directory, keeping the paired references intact."""
import argparse
from pathlib import Path

import torch

from exp.ablate_logkv import cache, train as old
from . import evaluate, paired, recheck, relay, report, train


def replay(root):
    root.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    for seed in range(4):
        cohort = root if seed < 2 else root/"hold"
        for task in (("dialogue", "pcfg") if seed < 2 else ("dialogue",)):
            cache.cache(cohort, task, seed)
            modes = report.TASKS[task] if seed < 2 else ("point", "relay")
            for mode in modes:
                if mode in ("local", "full"):
                    continue
                if mode in evaluate.ORIGINAL:
                    old.train(mode, seed, "phase", cohort, task)
                else:
                    train.train(cohort, task, mode, seed)
            torch.set_float32_matmul_precision("highest")
            if seed < 2:
                evaluate.evaluate(root, seed, task, modes)
                if task == "dialogue":
                    paired.paired(root, seed, paired.MODES)
        relay.check(root, seed)
        if seed < 2:
            for mode in recheck.MODES:
                train.train(root, "bytes", mode, seed)
            recheck.recheck(root, seed, recheck.MODES)
    report.export(root, root/"report")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    replay(**vars(p.parse_args()))
