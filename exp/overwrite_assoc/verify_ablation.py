"""Recount the isolated interventions and compare to the verified primary runs."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from exp.multihead_assoc import copy_eval
from exp.multihead_assoc.audit import LATE, TASKS, read, verify_bytes
from exp.multihead_assoc.evaluate import store
from exp.stacked_assoc.report import verify_gold
from exp.sync_logkv.train import digest

from . import factory, report


def verify(root, dest):
    if not __debug__:
        raise RuntimeError("Use assertions for verification")
    torch.set_num_threads(1)
    sample = copy_eval._examples("many", copy_eval.CASES["many"])
    result = {}
    for task in TASKS:
        doc = read(dest / f"{task}.json")
        for stage, by_mode in doc["runs"].items():
            records = {}
            usage = set()
            for mode in factory.PAIRED[1:]:
                rows = []
                for ref in by_mode[mode]:
                    directory = root / "eval" / f"{task}-{mode}-{ref['seed']}" / stage
                    row = read(directory / "ablated.json")
                    assert all(
                        row[k] == ref[k] for k in ("mode", "seed", "task", "stage", "weights_sha256")
                    )
                    if task == "selective":
                        path = directory / "ablated.pt"
                        assert digest(path) == row["sha256"]
                        pred = torch.load(path, weights_only=True, map_location="cpu")
                        assert row["copy"] == copy_eval._score(copy_eval.CASES["many"], *sample, pred)
                        original = ref["copy"]["many"]["request_accuracy"]
                        ablated = row["copy"]["request_accuracy"]
                    elif task == "bytes":
                        verify_bytes(dict(row, data=doc["data"]), doc["data"])
                        original, ablated = [r["bytes"]["carry"]["0-2048"]["bpb"] for r in (ref, row)]
                        for item in row["bytes"].values():
                            del item["documents"]
                    else:
                        verify_gold(task, row)
                        key = "get_accuracy" if task == "dialogue" else "close_accuracy"
                        original, ablated = [r["gold"][LATE][key] for r in (ref, row)]
                    assert (original, ablated) == (row["original"], row["ablated"])
                    usage.add(row["usage"]["sha256"])
                    rows.append(row)
                totals = {k: mean(r[k] for r in rows) for k in ("original", "ablated")}
                for key in ("erase_only", "write", "erase"):
                    totals[key] = mean(
                        x for row in rows for layer in row["usage"]["layers"] for x in layer[key]
                    )
                records[mode] = {"summary": totals, "runs": rows}
            assert len(usage) == 1
            result[task + "-" + stage] = records
    store(dest / "ablated.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, default=report.DOC)
    verify(**vars(p.parse_args()))
