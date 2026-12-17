"""Reproduce the full study from the original single-request parents on one GPU."""
import argparse
from pathlib import Path

from .audit import ARMS, STRESSED
from .confirm import run as confirm
from .evaluate import CASES, evaluate
from .report import export
from .stress import PROBES, run as stress
from .train import BASE, train


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    for seed in range(4):
        for variant, modes in ARMS.items():
            for mode in modes:
                if "-" in mode or mode == "base":
                    continue
                train(seed, mode, variant, 200, 32, root, BASE, .05, .0003)
                if mode in STRESSED:
                    name = f"{variant}-{mode}-{seed}"
                    stress(root/name/"final.pt", root/"stress"/name, PROBES)
            evaluate(root, BASE, seed, variant, modes, 512, 32, CASES, "eval")
        confirm(seed, root)
    export(root, root/"report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="New, unused output directory")
    run(**vars(parser.parse_args()))
