"""Consolidate per-mode measurements after validating source inputs and checkpoints."""
import argparse
from pathlib import Path

import torch

from exp.multihead_assoc.audit import TASKS, read
from exp.multihead_assoc.evaluate import store
from exp.sync_logkv.train import digest
from . import clocks, factory, mask, routing


def combine(root, dest):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    outputs = {}
    for name in ("clocks", "routing"):
        doc = dict(data={}, runs={}, summary={})
        for task, n in TASKS.items():
            doc["summary"][task] = {}
            for mode in factory.MODES:
                part = read(root / "diagnostics" / f"{task}-{mode}" / f"{name}.json")
                data = part["data"][task]
                assert doc["data"].setdefault(task, data) == data
                doc["summary"][task][mode] = part["summary"][task][mode]
                for seed in range(n):
                    label = f"{task}-{mode}-{seed}"
                    row = part["runs"][label]
                    stage = "sync" if task == "selective" else "phase"
                    assert row["weights_sha256"] == digest(factory.path(root, task, mode, seed, stage))
                    doc["runs"][label] = row
        outputs[name] = doc
    assert outputs["clocks"]["data"] == outputs["routing"]["data"]
    masked = {}
    for label, row in outputs["clocks"]["runs"].items():
        if row["task"] != "selective":
            continue
        run = root / "eval" / label
        d = mask.recount(run / "mask.pt")
        assert d == read(run / "mask.json") and d["weights_sha256"] == row["weights_sha256"]
        primary = read(run / "result.json")["copy"]["many"]
        d["matches_primary"] = primary["prediction_sha256"] == d["scores"]["intact"]["prediction_sha256"]
        masked[label] = d
    for name, doc in outputs.items():
        store(dest / f"{name}.json", doc)
    store(dest / "mask.json", masked)


def measure(root):
    for task, n in TASKS.items():
        for mode in factory.MODES:
            path = root / "diagnostics" / f"{task}-{mode}"
            for module in (clocks, routing):
                module.report(root, path, [task], [mode], range(n))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--measure", action="store_true")
    args = p.parse_args()
    if args.measure:
        measure(args.root)
    combine(args.root, args.dest)
