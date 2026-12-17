"""Decode and verify SET/GET on the two branches of each matched restart."""

import argparse
from pathlib import Path

import torch

from exp.multihead_assoc.audit import TASKS, read
from exp.multihead_assoc.evaluate import store
from exp.stacked_assoc.report import metrics, verify_dialogue, verify_gold

from . import delayed, evaluate, factory, report

BRANCHES = ("fixed", "delayed")


def generate(root, seed):
    for branch in BRANCHES:
        evaluate.evaluate(
            root / "delayed" / branch, "dialogue", "both", seed, stage="phase", generation=True
        )


def verify(root, dest):
    if not __debug__:
        raise RuntimeError("Enable assertions to verify checkpoint and transcript hashes")
    torch.set_num_threads(1)
    rows = {b: [] for b in BRANCHES}
    for seed in range(TASKS["dialogue"]):
        pair = delayed.verify(root, seed)
        assert pair["fixed"]["fork_sha256"] == pair["delayed"]["fork_sha256"]
        for branch, row in pair.items():
            folder = root / "delayed" / branch / "eval" / f"dialogue-both-{seed}" / "phase"
            gen = read(folder / "generation.json")
            assert gen["weights_sha256"] == row["weights_sha256"]
            assert gen["task"] == "dialogue" and gen["seed"] == seed
            verify_gold("dialogue", row)
            verify_dialogue(folder, gen)
            rows[branch].append({**row, **gen})
    summary = {k: metrics("dialogue", v) for k, v in rows.items()}
    dest.mkdir(parents=True, exist_ok=True)
    store(dest / "delayed.json", {"summary": summary, "runs": rows})
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(TASKS["dialogue"]))
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    parser.add_argument("--dest", type=Path, default=report.DOC)
    args = parser.parse_args()
    if args.seed is None:
        verify(args.root, args.dest)
    else:
        generate(args.root, args.seed)
