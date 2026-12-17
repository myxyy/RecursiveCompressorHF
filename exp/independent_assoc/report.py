"""Aggregate verified matched comparisons. Retain each training seed and clock donor."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc import factory as shared
from exp.multihead_assoc import report as previous
from exp.multihead_assoc.audit import TASKS, read, verify_bytes
from exp.multihead_assoc.evaluate import store
from exp.multihead_assoc.intervene import FRESH
from exp.standalone_assoc import bytes_data, overlap
from . import audit, factory


def paired(samples, pool, valid):
    ids = np.random.default_rng(812).integers(len(valid), size=(5000, len(valid)))
    matched = [overlap.find(pool, valid, s) for s in (0, 1)]
    keep = np.ones(len(valid), dtype=bool)
    for v in matched:
        keep[v["rows"]] = False
    counts = valid[:, 1:].ne(bytes_data.PAD).sum(1).numpy()

    def bits(group):
        docs = [r["bytes"]["carry"]["documents"] for r in samples[group]]
        return np.array([[v["0-2048"]["bits"] for v in row] for row in docs])

    diff = (bits("independent") - bits("shared")).mean(0)
    dist = diff[ids].sum(1) / counts[ids].sum(1)
    return dict(diff_bpb=float(diff.sum()/counts.sum()),
                document_bootstrap_95=np.quantile(dist, [.025, .975]).tolist(),
                matches=matched, unmatched=float(diff[keep].sum()/counts[keep].sum()))


def summary(task, rows):
    out = previous.summarize(task, rows)
    if task == "selective" and "extra" in rows[0]:
        out["extra"] = {k:previous.totals([r["extra"][k] for r in rows]) for k in FRESH}
    return out


def tie_scores(task, runs):
    donors = [r for group in runs for r in group]
    if task == "selective":
        return {metric:mean(r["many"][metric] for r in donors)
                for metric in ("digit_accuracy", "series_accuracy", "request_accuracy")}
    out = previous.summarize(task, donors)
    if task == "dialogue":
        out["held"] = mean(r["held"]["accuracy"] for r in donors)
    return out


def compact(row):
    row.pop("data", None)
    for kind in row.get("bytes", {}).values():
        kind.pop("documents", None)
    if "feedback" in row:
        row["feedback"].pop("passes_per_block", None)
    return row


def report(root, dest, tasks):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    for task in tasks:
        print("Checking", task, flush=True)
        data = None
        if task == "bytes":
            pool, valid, data = bytes_data.load()
        elif task != "selective":
            _, data = transfer.examples(task)
        evidence, results = {}, {}
        for mode in factory.MODES:
            samples = {k:[] for k in ("shared", "independent", "shared_adjusted", "adjusted")}
            donors = []
            for seed in range(TASKS[task]):
                label = f"{task}-{mode}-{seed}"
                stages = audit.training(root, task, mode, seed)
                evidence[label] = stages
                stage = stages["sync" if task == "selective" else "phase"]
                source = shared.ROOT / "eval" / label
                baseline = read(source / "result.json")
                assert baseline["weights_sha256"] == stage["shared_sha256"]
                assert baseline.get("data") == data
                if task == "bytes":
                    verify_bytes(baseline, data)
                samples["shared"].append(baseline)
                samples["shared_adjusted"].append(previous.adjusted(source, baseline))
                row = audit.verify(root, task, mode, seed, stage, data)
                samples["independent"].append(row)
                samples["adjusted"].append(audit.verify(root, task, mode, seed, stage, data, True))
                donors.append(audit.tied(root / "eval" / label / "tied", row))
                print(label, flush=True)
            group = {k: summary(task, v) for k, v in samples.items()}
            group["tied"] = tie_scores(task, donors)
            if task == "bytes":
                group["paired"] = paired(samples, pool, valid)
            runs = {k:[compact(r) for r in samples[k]] for k in ("independent", "adjusted")}
            runs["tied"] = [[compact(r) for r in seed] for seed in donors]
            results[mode] = dict(summary=group, runs=runs)
        store(dest / f"{task}.json", dict(data=data, training=evidence, **results))
        print(task, len(evidence), "models,", sum(v["checks"] for e in evidence.values()
                                                 for v in e.values()), "training checks", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--tasks", choices=TASKS, default=list(TASKS), nargs="+")
    report(**vars(p.parse_args()))
