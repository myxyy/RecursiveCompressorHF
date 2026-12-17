"""Freeze the mild weights and change only the inference-time threshold."""
import argparse
from pathlib import Path
import torch
from .reference import prepare
from .evaluate import evaluate
from .diagnose import diagnose
from .conditional import evaluate as stratify


def intervene(root, seed):
    src = root/f"dialogue-mild-{seed}"
    run = root/f"dialogue-mild-post-{seed}"
    prepare(run, src, None, "mild-post", .1)
    evaluate(run)
    diagnose(run)
    stratify(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    for s in args.seeds:
        intervene(args.root, s)
