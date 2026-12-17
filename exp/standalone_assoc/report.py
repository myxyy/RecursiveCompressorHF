"""Audit paired inputs and checkpoints; export raw, per-seed and paired summaries."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from exp.ablate_logkv import train as old, transfer
from exp.ablate_logkv.report import checkpoint as read_run, read
from . import bytes_data, overlap, paired, recheck, train
from .evaluate import ROOT, checkpoint

TASKS = {"dialogue": (*paired.MODES, "aligned", "aligned_content"),
         "pcfg": ("point_no", "bare", "content", "point", "self_no", "self", "local", "full")}
EARLY, LATE = ("0-2048", "32768-65536")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def verify(root, task, mode, seed, digest, audit):
    is_byte = task == "bytes"
    path = (root/f"bytes-{mode}-{seed}"/"phase"/"final.pt" if is_byte else
            checkpoint(root if seed < 2 else root/"hold", task, mode, seed))
    assert old.adapt.digest(path) == digest
    name = f"{task}-{mode}-{seed}"
    if name in audit:
        assert audit[name]["weights_sha256"] == digest
        return audit[name]["parameters"]
    cfg, state, log = read_run(path.parent)
    model, init, addr = train.make(task, mode, seed)
    assert cfg["seed"] == seed and cfg["task"] == task
    assert cfg.get("init", cfg.get("shared_init")) == init
    assert cfg["parameters"] == sum(p.numel() for p in model.parameters())
    if mode != "full" or is_byte:
        assert cfg["mode"] == mode
    if is_byte:
        parent = root/f"bytes-point_no-{seed}"/"phase"
    else:
        parent = old.adapt.BASE/f"{task}-contextual-{seed}"
    reference, _, ref = read_run(parent)
    assert reference["address_init"] == addr
    if is_byte:
        assert cfg["data"] == reference["data"]
    baseline = dict(train.make(task, "full", seed)[0].named_parameters())
    for k, p in model.named_parameters():
        if k == "taps":
            assert mode == "relay" and not p.any()
        else:
            assert torch.equal(p, baseline[k])
    assert [r["step"] for r in log] == [1] + list(range(100, cfg["steps"]+1, 100))
    for a, b in zip(log, ref, strict=True):
        assert all(a[k] == b[k] for k in ("data_sha256", "tokens", "step"))
        assert math.isfinite(a["loss"]) and math.isfinite(a["ce"])
        if is_byte:
            assert a["labels_sha256"] == b["labels_sha256"]
    model.load_state_dict(state)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    audit[name] = dict(weights_sha256=digest, train_sha256=log[-1]["data_sha256"],
                       tokens=log[-1]["tokens"], steps=cfg["steps"], parameters=cfg["parameters"],
                       shared_init=init, address_init=addr,
                       labels_sha256=log[-1].get("labels_sha256"),
                       existing=not path.is_relative_to(root))
    return cfg["parameters"]


def gold(task, rows):
    summary = {}
    for w in EARLY, LATE:
        cells = [r["gold"][w] for r in rows]
        keys = (("get_accuracy",) if task == "dialogue"
                else ("nll", "illegal_probability", "close_accuracy"))
        summary[w] = {k:mean(c[k] for c in cells) for k in keys}
        groups = ("by_age_turns",) if task == "dialogue" else ("by_gap", "by_children")
        prefix = "get" if task == "dialogue" else "close"
        for group in groups:
            for c in cells:
                for k in ("count", "correct"):
                    assert sum(v[k] for v in c[group].values()) == c[f"{prefix}_{k}"]
                assert c[f"{prefix}_accuracy"] == c[f"{prefix}_correct"]/c[f"{prefix}_count"]
            summary[w][group] = {k:mean(c[group][k]["accuracy"] for c in cells)
                                 for k in cells[0][group]}
    return summary


def synthetics(root, task, audit):
    _, data = transfer.examples(task)
    out = dict(data=data, summary={}, rows=[])
    for mode in TASKS[task]:
        rows = []
        for seed in range(2):
            row = read(root/f"{task}-{mode}-{seed}.json")
            assert (row["mode"], row["task"], row["seed"], row.pop("data")) == (mode, task, seed, data)
            assert row["parameters"] == verify(root, task, mode, seed, row["model_sha256"], audit)
            if mode in ("full", "local"):
                name = task + ("-retrained" if mode == "local" else "") + ".json"
                hist = read(old.ROOT/"transfer"/name)
                previous = next(v for v in hist["rows"] if v["mode"] == mode and v["seed"] == seed)
                assert previous["checkpoint_sha256"] == row["model_sha256"]
                for w, result in previous["windows"].items():
                    assert all(row["gold"][w][k] == v for k,v in result.items())
            if task == "dialogue" and mode in paired.MODES:
                f = row["feedback"]
                assert f["converged"] and f["verified_tokens_per_stream"] == 65536
                assert (f["seed"], f["streams"], f["chunk"]) == (50000, 16, 4096)
                p = read(root/f"paired-{mode}-{seed}.json")
                assert p["model_sha256"] == row["model_sha256"]
                for w in ("early", "late", "all"):
                    for k in ("set_count", "get_count"):
                        assert f[w][k] == p[w][k]
                    for score in (f[w], p[w]):
                        assert score["exact_correct"] <= score["value_correct"] <= score["get_count"]
                        assert score["exact_accuracy"] == score["exact_correct"]/score["get_count"]
                row["paired"] = p
            rows.append(row)
        summary = gold(task, rows)
        if task == "dialogue" and mode in paired.MODES:
            for kind in ("paired", "feedback"):
                summary[kind] = {w:{k:mean(r[kind][w][k] for r in rows) for k in
                                ("exact_accuracy", "value_accuracy", "format_accuracy", "set_exact_accuracy")}
                                 for w in ("early", "late")}
        out["summary"][mode] = summary
        out["rows"].extend(rows)
    return out


def stability(root, audit, data):
    rows = []
    for seed in range(4):
        r = read(root/f"relay-{seed}.json")
        assert r["seed"] == seed and data == r["data"]
        for mode, result in r["models"].items():
            verify(root, "dialogue", mode, seed, result["model_sha256"], audit)
        rows.append(r["models"])
    return dict(rows=rows, summary={m:gold("dialogue", [r[m] for r in rows]) for m in rows[0]})


def byte_data(root, audit):
    pool, valid, meta = bytes_data.load()
    matches = [overlap.find(pool, valid, seed) for seed in range(2)]
    keep = np.ones(len(valid), dtype=bool)
    for r in matches:
        keep[r["rows"]] = False
    out = dict(data=meta, overlap=matches, rows=[], summary={}, paired={})
    doc_bits = {}
    for mode in recheck.MODES:
        doc_bits[mode] = []
        seeds = []
        for seed in range(2):
            run = root/f"bytes-{mode}-{seed}"/"phase"
            row = read(run/"checked.json")
            assert read(run/"config.json")["data"] == meta
            row["parameters"] = verify(root, "bytes", mode, seed, row["model_sha256"], audit)
            assert row["carry"]["0-256"] == row["reset"]["0-256"]
            for k in ("carry", "reset"):
                docs = row[k].pop("documents")
                assert len(docs) == len(valid)
                for w, stats in row[k].items():
                    n = np.array([d[w]["targets"] for d in docs])
                    b = np.array([d[w]["bits"] for d in docs])
                    assert n.sum() == stats["targets"] and abs(b.sum() - stats["bits"]) < 1e-7
                    assert abs(b.sum()/n.sum() - stats["bpb"]) < 1e-10
                    if w == "0-2048" and k == "carry":
                        assert int(n.sum()) == meta["validation"]["targets"]
                        assert np.array_equal(n, valid[:, 1:].ne(-100).sum(-1).numpy())
                        counts = n
                        doc_bits[mode].append(b)
                        row["unmatched_bpb"] = float(b[keep].sum()/n[keep].sum())
            row.update(seed=seed, mode=mode)
            seeds.append(row)
        score = {kind:{k:mean(r[kind][k]["bpb"] for r in seeds) for k in seeds[0][kind]}
                 for kind in ("carry", "reset")}
        score["unmatched_bpb"] = mean(r["unmatched_bpb"] for r in seeds)
        score["carry_gain"] = {k:score["reset"][k]-score["carry"][k] for k in score["carry"]}
        out["summary"][mode] = score
        out["rows"].extend(seeds)
    # Resample documents as pairs. Each resampled document keeps both trained seeds.
    ids = np.random.default_rng(812).integers(len(valid), size=(5000, len(valid)))
    for mode in ("point", "self", "full"):
        diff = np.mean(doc_bits[mode+"_no"], axis=0) - np.mean(doc_bits[mode], axis=0)
        gains = diff[ids].sum(-1)/counts[ids].sum(-1)
        out["paired"][mode] = dict(gain=float(diff.sum()/counts.sum()),
                                   doc_bootstrap_95=np.quantile(gains, [.025, .975]).tolist(),
                                   unmatched_gain=float(diff[keep].sum()/counts[keep].sum()))
    return out


def export(root, dest):
    if not __debug__:
        raise RuntimeError("Requires assertions")
    torch.set_num_threads(1)
    dest.mkdir(parents=True, exist_ok=True)
    audit = {}
    for task in TASKS:
        out = synthetics(root, task, audit)
        save(dest/f"{task}.json", out)
        if task == "dialogue":
            save(dest/"relay.json", stability(root, audit, out["data"]))
    save(dest/"bytes.json", byte_data(root, audit))
    save(dest/"audit.json", audit)
    print(len(audit), "checkpoints verified,", sum(not r["existing"] for r in audit.values()), "new")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--dest", type=Path, required=True)
    export(**vars(p.parse_args()))
