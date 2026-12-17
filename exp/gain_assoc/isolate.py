"""Reset one gain family at a time in models trained with both families."""

import argparse
from pathlib import Path

import numpy as np
import torch

from exp.multihead_assoc.audit import read, verify_bytes
from exp.multihead_assoc.evaluate import store
from exp.standalone_assoc import bytes_data, bytes_eval
from exp.sync_logkv.train import digest

from . import factory, report

MODES = ("both", "shared")
SETTINGS = ("strength", "focus")


@torch.no_grad()
def reset(model, which):
    if model.mode not in MODES or which not in SETTINGS:
        raise ValueError((model.mode, which))
    for block in model.blocks:
        getattr(block.memory, which + "_gain").fill_(1.0)


@torch.inference_mode()
def measure(root, mode, seed, valid, info, compute):
    source = root if seed < 2 else root / "replicates"
    path = factory.path(source, "bytes", mode, seed, "phase")
    checkpoint = digest(path)
    model = factory.load(source, "bytes", mode, seed)
    before = factory.gains(model)
    folder = root / "isolate" / f"bytes-{mode}-{seed}"
    if compute:
        folder.mkdir(exist_ok=True, parents=True)
    rows = {}
    for which in SETTINGS:
        model = factory.load(source, "bytes", mode, seed)
        reset(model, which)
        after = factory.gains(model)
        for name in SETTINGS:
            if name == which:
                assert torch.tensor(after[name]).eq(1.0).all()
            else:
                assert after[name] == before[name]
        out = folder / f"{which}.json"
        meta = {
            "mode": mode,
            "seed": seed,
            "task": "bytes",
            "data": info,
            "weights_sha256": checkpoint,
            "reset": which,
            "before": before,
            "after": after,
        }
        if compute and not out.exists():
            row = dict(meta, bytes=bytes_eval.evaluate(model, valid, "cuda"))
            verify_bytes(row, info)
            store(out, row)
        row = read(out)
        assert all(row[k] == v for k, v in meta.items())
        verify_bytes(row, info)
        del row["data"]
        for part in row["bytes"].values():
            del part["documents"]
        rows[which] = row
        print(mode, seed, which, row["bytes"]["carry"][report.WINDOW]["bpb"], flush=True)
    return rows


def run(root, seeds, dest):
    if not __debug__:
        raise RuntimeError("Enable assertions to check per-document scores")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    _, valid, info = bytes_data.load()
    rows = {mode: [] for mode in MODES}
    for seed in seeds or range(8):
        for mode in MODES:
            rows[mode].append(measure(root, mode, seed, valid, info, seeds is not None))
    if seeds:
        return
    original = read(dest / "bytes.json")
    assert original["data"] == info
    summary = {}
    for mode, runs in rows.items():
        main = original["runs"]["phase"][mode]
        scores = original["loss"][mode]["bpb"]
        summary[mode] = {}
        for setting in SETTINGS:
            assert all(
                r[setting]["weights_sha256"] == m["weights_sha256"] and m["seed"] == i
                for i, (r, m) in enumerate(zip(runs, main, strict=True))
            )
            summary[mode][setting] = report.paired(
                [r[setting]["bytes"]["carry"][report.WINDOW]["bpb"] for r in runs], scores
            )
        both = original["paired_interventions"][mode]["fixed"]
        summary[mode]["both"] = both
        effects = [summary[mode][k]["seed_deltas"] for k in SETTINGS]
        summary[mode]["interaction"] = (np.array(both["seed_deltas"]) - np.sum(effects, axis=0)).tolist()
    store(dest / "isolate.json", {"summary": summary, "runs": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, default=report.DOC)
    p.add_argument("--seeds", nargs="+", type=int, choices=range(8))
    run(**vars(p.parse_args()))
