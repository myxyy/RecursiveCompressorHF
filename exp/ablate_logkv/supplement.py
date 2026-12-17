"""Audit transfer metadata and aggregate paired teacher-forced metrics."""
import argparse
import json
import math
from pathlib import Path
import statistics

from . import confirm, transfer
from .report import checkpoint, read
from .train import ROOT, adapt


def auxiliary(root, task):
    raw = []
    for train in (False, True):
        file = root/"transfer"/(task + ("-retrained" if train else "") + ".json")
        data = read(file)
        assert data["teacher_forced"] and not data["missing"] and data["task"] == task
        assert data["retrained"] == train
        assert (data["chunk"], data["batch"]) == (4096,4)
        if train:
            assert examples == data["examples"]
        else:
            examples = data["examples"]
        modes = ("local",) if train else transfer.MODES
        seeds = range(2) if train else transfer.SEEDS[task]
        assert [(r["seed"], r["mode"]) for r in data["rows"]] == [(s,m) for s in seeds for m in modes]
        for row in data["rows"]:
            seed, mode = row["seed"], row["mode"]
            parent = adapt.BASE/f"{task}-contextual-{seed}"
            assert adapt.digest(parent/"final.pt") == row["parent_sha256"]
            run = root/f"{task}-{mode}-{seed}"/"phase" if train else parent
            assert adapt.digest(run/"final.pt") == row["checkpoint_sha256"]
            if train:
                ref, _, old = checkpoint(parent)
                cfg, _, new = checkpoint(run)
                assert cfg["parameters"] == ref["parameters"] == row["parameters"]
                assert cfg["init"] == ref["shared_init"]
                assert cfg["task"] == task and cfg["mode"] == "local"
                for a,b in zip(old,new,strict=True):
                    assert all(a[k] == b[k] for k in ("step","tokens","data_sha256"))
            for a,b in transfer.WINDOWS:
                r = row["windows"][f"{a}-{b}"]
                assert r["tokens"] == examples["streams"]*(b-a)
                if task == "dialogue":
                    assert 0 <= r["get_correct"] <= r["get_count"]
                    assert r["get_accuracy"] == r["get_correct"]/r["get_count"]
                else:
                    assert math.isfinite(r["nll"]) and 0 <= r["illegal_probability"] <= 1.
        raw.append(data)
    # Equal input sizes per seed. Keep both the original set and paired subset.
    summary = {}
    for train, data in enumerate(raw):
        for mode in sorted({r["mode"] for r in data["rows"]}):
            for n in ([2,4] if task == "dialogue" and not train else [2]):
                rows = [r for r in data["rows"] if r["seed"] < n and r["mode"] == mode]
                assert len(rows) == n
                key = ("train-" if train else "cut-") + mode + f"-n{n}"
                summary[key] = {}
                for a,b in transfer.WINDOWS:
                    w = f"{a}-{b}"
                    cells = [r["windows"][w] for r in rows]
                    if task == "dialogue":
                        total = sum(c["get_count"] for c in cells)
                        correct = sum(c["get_correct"] for c in cells)
                        stats = dict(correct=correct, count=total, accuracy=correct/total)
                    else:
                        stats = dict(tokens=sum(c["tokens"] for c in cells),
                                     nll=statistics.mean(c["nll"] for c in cells),
                                     illegal=statistics.mean(c["illegal_probability"] for c in cells))
                    summary[key][w] = stats
    return dict(summary=summary, raw=raw)


def export(root, dest):
    if not __debug__:
        raise RuntimeError("Assertions required")
    dest.mkdir(parents=True, exist_ok=True)
    items = dict(confirmation=confirm.check(root), bench=read(root/"bench.json"))
    for task in ("dialogue", "pcfg"):
        items[task] = auxiliary(root, task)
    for name, content in items.items():
        (dest/f"{name}.json").write_text(json.dumps(content, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--dest", type=Path, required=True)
    export(**vars(p.parse_args()))
