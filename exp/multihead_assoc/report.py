"""CPU-only recount, matched comparisons, and compact audit trail."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from exp.ablate_logkv import transfer
from exp.standalone_assoc import bytes_data, overlap
from exp.sync_logkv.train import digest
from . import audit, copy_eval, factory, intervene
from .audit import EARLY, LATE, read
from .evaluate import store


def totals(rows):
    total = {k:sum(v[k] for v in rows) for k in
             ("n", "all_exact", "correct", "digits", "request_exact", "requests")}
    return dict(total, series_accuracy=total["all_exact"]/total["n"],
                request_accuracy=total["request_exact"]/total["requests"],
                digit_accuracy=total["correct"]/total["digits"])


def summarize(task, rows):
    if task == "selective":
        return {k:totals([r["copy"][k] for r in rows]) for k in copy_eval.CASES}
    if task == "bytes":
        return {kind:{w:mean(r["bytes"][kind][w]["bpb"] for r in rows)
                      for w in rows[0]["bytes"][kind] if w != "documents"} for kind in ("carry", "reset")}
    keys = ("get_accuracy",) if task == "dialogue" else ("nll", "illegal_probability", "close_accuracy")
    agg = {w:{k:mean(r["gold"][w][k] for r in rows) for k in keys} for w in (EARLY, LATE)}
    group = "by_age_turns" if task == "dialogue" else "by_gap"
    agg[group] = {k:mean(r["gold"][LATE][group][k]["accuracy"] for r in rows)
                  for k in rows[0]["gold"][LATE][group]}
    if "feedback" in rows[0]:
        agg.update(feedback=mean(r["feedback"]["late"]["exact_accuracy"] for r in rows),
                   paired=mean(r["paired"]["late"]["exact_accuracy"] for r in rows),
                   held=mean(r["held"]["accuracy"] for r in rows),
                   all_off=mean(r["probe"]["all_off_accuracy"] for r in rows))
    return agg


def byte_effect(rows, pool, valid):
    # Pair both heads on each document, preserve the training seeds as a pair.
    ids = np.random.default_rng(812).integers(len(valid), size=(5000, len(valid)))
    counts = valid[:, 1:].ne(-100).sum(1).numpy()
    matched = [overlap.find(pool, valid, s) for s in (0, 1)]
    keep = np.ones(len(valid), dtype=bool)
    for v in matched:
        keep[v["rows"]] = False
    bits = {}
    for mode, runs in rows.items():
        bits[mode] = []
        for row in runs:
            docs = row["bytes"]["carry"]["documents"]
            assert np.array_equal([d["0-2048"]["targets"] for d in docs], counts)
            bits[mode].append([d["0-2048"]["bits"] for d in docs])
    result = dict(overlap=matched)
    for mode in ("h2", "h4"):
        diff = (np.array(bits[mode])-np.array(bits["h1"])).mean(0)
        dist = diff[ids].sum(1)/counts[ids].sum(1)
        result[mode] = dict(bpb_difference=float(diff.sum()/counts.sum()),
                            document_bootstrap_95=np.quantile(dist, [.025, .975]).tolist(),
                            unmatched=float(diff[keep].sum()/counts[keep].sum()))
    for runs in rows.values():
        for row in runs:
            for part in row["bytes"].values():
                del part["documents"]
    return result


def interventions(run, row):
    out = {}
    for tag in ("intervene", "confirm"):
        saved = run/f"{tag}.pt"
        diag = read(run/f"{tag}.json")
        assert diag["answers_sha256"] == digest(saved)
        assert diag["weights_sha256"] == row["weights_sha256"]
        answers = torch.load(saved, weights_only=True, map_location="cpu")
        assert diag["transition"] == row["transition"]
        assert diag["velocities"] == [[0., 0.]]+[[1., 0.]]*8+[[0., 1.]]
        for name, values in diag["results"].items():
            case = (copy_eval.CASES if tag == "intervene" else intervene.FRESH)[name]
            x, y, pos = case.examples()
            for change, v in values.items():
                a = answers[name+"-"+change]
                stats = copy_eval._score(case, x, y, pos, 997, a)
                if name in ("many", "repeat"):
                    stats["errors"] = intervene.errors(x, y, a, case.horizon)
                assert stats == v
            if tag == "intervene" and row["mode"] != "h1":
                primary = torch.load(run/"answers.pt", weights_only=True, map_location="cpu")["many"]
                diag["replay_changed_digits"] = int((primary != answers["many-unchanged"]).sum())
                diag["primary_errors"] = intervene.errors(x, y, primary, case.horizon)
        out[tag] = diag
    return out


def adjusted(run, row):
    d = read(run/"adjusted.json")
    assert all(d[k] == row[k] for k in ("mode", "task", "seed", "weights_sha256"))
    assert d["intervention"] == "both"
    if "feedback" in d:
        audit.verify_gold(run/"adjusted", dict(d, data=row["data"]), row["data"])
    if "copy" in d:
        f = run/"adjusted.pt"
        assert d["answers_sha256"] == digest(f)
        answers = torch.load(f, weights_only=True, map_location="cpu")
        for k, c in copy_eval.CASES.items():
            assert d["copy"][k] == copy_eval._score(c, *copy_eval._examples(k, c), answers[k])
    return d


def report(root, dest, tasks, partial=False):
    torch.set_num_threads(1)
    dest.mkdir(parents=True, exist_ok=True)
    training = {}
    for task in tasks:
        print("Verifying", task, flush=True)
        info = None
        if task == "bytes":
            pool, valid, info = bytes_data.load()
        elif task != "selective":
            _, info = transfer.examples(task)
        rows, changed, checks = {}, {}, {}
        for mode in factory.MODES:
            rows[mode] = []
            for seed in range(audit.TASKS[task]):
                label = f"{task}-{mode}-{seed}"
                run = root/"eval"/label
                r, training[label] = audit.verify(root, task, mode, seed, info)
                if task == "selective":
                    checks[label] = interventions(run, r)
                if mode != "h1" and not partial:
                    changed.setdefault(mode, []).append(adjusted(run, r))
                if info:
                    del r["data"]
                rows[mode].append(r)
        out = dict(data=info, summary={m:summarize(task, v) for m, v in rows.items()}, runs=rows)
        if task == "bytes":
            out["paired"] = byte_effect(rows, pool, valid)
        if changed:
            out["adjusted"] = dict(summary={m:summarize(task, v) for m, v in changed.items()},
                                   runs=changed)
        if checks:
            store(dest/"position.json", checks)
        store(dest/f"{task}.json", out)
    store(dest/"audit.json", training)
    if "selective" in tasks:
        diag = read(root/"overwrite.json")
        ref = read(root/"eval"/"selective-h2-0"/"intervene.json")
        assert diag["weights_sha256"] == ref["weights_sha256"]
        assert diag["answers_sha256"] == ref["answers_sha256"]
        store(dest/"overwrite.json", diag)
    if (root/"bench.json").is_file():
        store(dest/"bench.json", read(root/"bench.json"))
    print(len(training), "models,", sum(len(v) for v in training.values()), "stages verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--tasks", choices=list(audit.TASKS), nargs="+", default=list(audit.TASKS))
    p.add_argument("--partial", action="store_true", help="Skip checks for transferred interventions")
    report(**vars(p.parse_args()))
