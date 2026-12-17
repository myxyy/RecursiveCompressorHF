"""Validate the paired runs, recount the stored answers and aggregate by depth."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from exp.ablate_logkv import transfer
from exp.independent_assoc import clocks
from exp.multihead_assoc import copy_eval
from exp.multihead_assoc.audit import EARLY, LATE, TASKS, read, verify_bytes, verify_copy
from exp.multihead_assoc.evaluate import store
from exp.multihead_assoc.report import totals
from exp.standalone_assoc import bytes_data, overlap
from exp.sync_logkv.train import digest
from exp.trace_logkv.audit import stress
from . import audit, calibration as followup, evaluate, factory


def verify_gold(task, row):
    key = "get" if task == "dialogue" else "close"
    for window in (EARLY, LATE):
        g = row["gold"][window]
        assert g[key+"_accuracy"] == g[key+"_correct"] / g[key+"_count"]
        for group in (("by_age_turns",) if task == "dialogue" else ("by_gap", "by_children")):
            for metric in ("count", "correct"):
                assert sum(v[metric] for v in g[group].values()) == g[key+"_"+metric]


def verify_dialogue(run, row):
    f = row["feedback"]
    assert f["converged"] and f["verified_tokens_per_stream"] == 65536
    for w, count in (("early", 2056), ("late", 34975)):
        for result in (f[w], row["paired"][w]):
            assert result["get_count"] == count
            assert result["exact_accuracy"] == result["exact_correct"]/count
    assert row["replay"]["changed"] == 0
    assert digest(run / "held.jsonl") == row["held_sha256"]
    assert all(row["held"][k] == v for k, v in stress(run / "held.jsonl").items())
    assert row["held"]["accuracy"] == row["held"]["correct"]/128


def verify(root, task, mode, seed, inputs, calibration, info):
    evidence = audit.training(root, task, mode, seed)
    stage = "sync" if task == "selective" else "phase"
    run = root / "eval" / f"{task}-{mode}-{seed}"
    row = read(run / "result.json")
    assert (row["task"], row["mode"], row["seed"], row["stage"]) == (task, mode, seed, stage)
    assert all(row[k] == evidence[stage][k] for k in ("weights_sha256", "parameters"))
    assert row.get("data") == info
    for key, (x, valid) in (("context", inputs), ("calibration", calibration)):
        d = row[key]
        assert (d["input_sha256"], d["mask_sha256"]) == (transfer.sha(x), transfer.sha(valid))
        assert len(d["layers"]) == int(mode[1:]) and d["layers"][0]["mean_tv"] < 1e-5
        assert d["tokens"] == int(valid.sum())
        assert d["observed_ids"] == sorted(x[valid].unique().tolist())
    table = torch.load(run / "means.pt", weights_only=True, map_location="cpu")
    assert row["calibration"]["table_sha256"] == transfer.sha(table)
    assert table.shape == (int(mode[1:]), factory.VOCAB[task], 4, 2)
    valid = torch.isfinite(table).all((0, 2, 3))
    assert valid.nonzero().flatten().tolist() == row["calibration"]["observed_ids"]
    assert (table[:, valid] >= 0).all() and (table[:, valid].sum(-1) < 1.00001).all()
    if task == "selective":
        verify_copy(run, row)
        folder = run / "adjusted"
        adjusted = read(folder / "result.json")
        assert all(row[k] == adjusted[k] for k in ("task", "mode", "seed", "stage", "weights_sha256"))
        assert adjusted["intervention"] == "both"
        verify_copy(folder, adjusted)
        row["adjusted"] = adjusted
        f = run / "frozen.pt"
        assert digest(f) == row["frozen"]["answers_sha256"]
        answers = torch.load(f, weights_only=True, map_location="cpu")
        assert set(answers) == {"many", "mixed", "selective_short"}
        for name, answer in answers.items():
            case = copy_eval.CASES[name]
            assert row["frozen"]["copy"][name] == copy_eval._score(
                case, *copy_eval._examples(name, case), answer)
    elif task == "bytes":
        for item in (row, row["frozen"]):
            verify_bytes(dict(item, data=info, mode=mode), info)
    else:
        verify_gold(task, row)
        verify_gold(task, row["frozen"])
        if task == "dialogue":
            verify_dialogue(run, row)
            if mode == "d8":
                long = read(run / "long.json")
                (long_x, mask), steps = followup.longer(seed)
                assert long["seed"] == seed and long["weights_sha256"] == row["weights_sha256"]
                assert steps == long["steps"] and min(steps) > 16
                assert long["calibration"]["input_sha256"] == transfer.sha(long_x)
                assert long["calibration"]["mask_sha256"] == transfer.sha(mask)
                means = torch.load(run / "long_means.pt", weights_only=True, map_location="cpu")
                assert transfer.sha(means) == long["calibration"]["table_sha256"]
                verify_gold(task, long)
                row["long_calibration"] = long
    if mode == "d1":
        for key, value in row["frozen"].items():
            if key == "copy":
                assert all(row[key][k] == r for k, r in value.items())
            elif key != "answers_sha256":
                assert row[key] == value
    row.pop("data", None)
    return row, evidence


def metrics(task, rows):
    if task == "selective":
        return {k:totals([r["copy"][k] for r in rows]) for k in rows[0]["copy"]}
    if task == "bytes":
        return {kind:{k:mean(r["bytes"][kind][k]["bpb"] for r in rows)
                      for k in rows[0]["bytes"][kind] if k != "documents"}
                for kind in ("carry", "reset")}
    keys = ("get_accuracy",) if task == "dialogue" else ("nll", "illegal_probability", "close_accuracy")
    result = {w:{k:mean(r["gold"][w][k] for r in rows) for k in keys} for w in (EARLY, LATE)}
    group = "by_age_turns" if task == "dialogue" else "by_gap"
    result[group] = {k:mean(r["gold"][LATE][group][k]["accuracy"] for r in rows)
                     for k in rows[0]["gold"][LATE][group]}
    if "feedback" in rows[0]:
        result.update(held=mean(r["held"]["accuracy"] for r in rows),
                      paired=mean(r["paired"]["late"]["exact_accuracy"] for r in rows),
                      early_feedback=mean(r["feedback"]["early"]["exact_accuracy"] for r in rows),
                      feedback=mean(r["feedback"]["late"]["exact_accuracy"] for r in rows))
    return result


def differences(runs, pool, valid):
    """Pair documents across conditions, keeping training seeds fixed."""
    ids = np.random.default_rng(812).integers(len(valid), size=(5000, len(valid)))
    counts = valid[:, 1:].ne(bytes_data.PAD).sum(1).numpy()
    matches = [overlap.find(pool, valid, s) for s in (0, 1)]
    keep = np.ones(len(valid), dtype=bool)
    for v in matches:
        keep[v["rows"]] = False
    bits = {}
    for mode, rows in runs.items():
        for name, group in ((mode, rows), (mode+"_frozen", [r["frozen"] for r in rows])):
            docs = [r["bytes"]["carry"]["documents"] for r in group]
            bits[name] = np.array([[v["0-2048"]["bits"] for v in d] for d in docs])
            for r in group:
                for section in r["bytes"].values():
                    del section["documents"]
    out = dict(matches=matches)
    for right, left in [("d1", "d2"), ("d2", "d4"), ("d4", "d8")] + [
            (m, m+"_frozen") for m in factory.MODES]:
        diff = (bits[left] - bits[right]).mean(0)
        dist = diff[ids].sum(1) / counts[ids].sum(1)
        out[left+"-"+right] = dict(delta=float(diff.sum()/counts.sum()),
                                    interval_95=np.quantile(dist, [.025, .975]).tolist(),
                                    unmatched=float(diff[keep].sum()/counts[keep].sum()))
    return out


def report(root, dest, tasks):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    for task in tasks:
        info = None
        if task == "bytes":
            pool, valid, info = bytes_data.load()
        elif task != "selective":
            _, info = transfer.examples(task)
        diag = clocks.examples(task)
        stage = "sync" if task == "selective" else "phase"
        calib = [evaluate.calibration(task, seed, stage) for seed in range(TASKS[task])]
        models, scores, training = {}, {}, {}
        for mode in factory.MODES:
            rows = []
            for seed in range(TASKS[task]):
                label = f"{task}-{mode}-{seed}"
                row, training[label] = verify(root, task, mode, seed, diag, calib[seed], info)
                rows.append(row)
                print(label, flush=True)
            summary = dict(primary=metrics(task, rows),
                           frozen=metrics(task, [r["frozen"] for r in rows]))
            if task == "selective":
                summary["adjusted"] = metrics(task, [r["adjusted"] for r in rows])
            if task == "dialogue" and mode == "d8":
                summary["long_calibration"] = metrics(task, [r["long_calibration"] for r in rows])
            summary["layers"] = [
                {k:mean(r["context"]["layers"][i][k] for r in rows)
                 for k in ("mean_tv", "argmax_change")} for i in range(int(mode[1:]))]
            scores[mode], models[mode] = summary, rows
        doc = dict(data=info, training=training, summary=scores, runs=models)
        if task == "bytes":
            doc["paired"] = differences(models, pool, valid)
        store(dest / f"{task}.json", doc)
        print(task, len(training), "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--tasks", choices=TASKS, default=list(TASKS), nargs="+")
    report(**vars(p.parse_args()))
