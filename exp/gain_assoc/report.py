"""Re-audit fitted models, score paired checks and aggregate by training seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc.audit import TASKS, read, verify_bytes
from exp.multihead_assoc.evaluate import store
from exp.overwrite_assoc import audit as previous_audit
from exp.overwrite_assoc import factory as previous
from exp.overwrite_assoc import report as earlier
from exp.overwrite_assoc import reuse, stability
from exp.stacked_assoc.report import metrics, verify_gold
from exp.standalone_assoc import bytes_data, overlap

from . import audit, factory, intervene, replicates

DOC = Path("doc/experiments/gain-assoc-20261217")
BASELINES = ("control", "motion", "hybrid")
MODES = (*BASELINES, *factory.MODES)
WINDOW = "0-2048"


def verify_intervention(root, primary, trained, setting, info):
    task, mode, seed, stage = (primary[k] for k in ("task", "mode", "seed", "stage"))
    folder = root / "eval" / f"{task}-{mode}-{seed}" / stage
    row = read(folder / f"{setting}.json")
    for k in ("task", "mode", "seed", "stage", "parameters", "weights_sha256"):
        assert primary[k] == row[k], (folder, k)
    assert row["setting"] == setting and row["before"] == trained["gains"]
    model = factory.load(root, task, mode, seed, stage)
    intervene.apply(model, setting)
    assert factory.gains(model) == row["after"]
    assert row.get("data") == info
    if task == "selective":
        intervene.verify_copy(folder, row)
    elif task == "bytes":
        verify_bytes(row, info)
    else:
        verify_gold(task, row)
    row.pop("data", None)
    return row


def _trajectory(root, task, mode, seed, stage):
    log = factory.path(root, task, mode, seed, stage).with_name("train.jsonl")
    return {r["step"]: r["gains"] for r in map(json.loads, log.read_text().splitlines())}


def collect(root, task, full):
    info = None
    if task == "bytes":
        info = bytes_data.load()[2]
    elif task != "selective":
        _, info = transfer.examples(task)
    stages = earlier.BRANCHES if task == "selective" else ("phase",)
    runs = {s: {} for s in stages}
    summary = {s: {} for s in stages}
    training = {}
    for mode in MODES:
        new = mode in factory.MODES
        source = root if new else previous.ROOT
        verifier = audit if new else previous_audit
        training[mode] = []
        for seed in range(TASKS[task]):
            trained = verifier.training(source, task, mode, seed)
            training[mode].append(trained)
            if new:
                for stage, row in trained.items():
                    row["trajectory"] = _trajectory(root, task, mode, seed, stage)
            for stage in stages:
                row = earlier.verify_score(source, task, mode, seed, stage, info, trained[stage], full)
                runs[stage].setdefault(mode, []).append(row)
                if full and new and stage == stages[-1]:
                    row["interventions"] = {
                        setting: verify_intervention(root, row, trained[stage], setting, info)
                        for setting in intervene.settings(mode)
                    }
        print("verified", task, mode, flush=True)
    for stage in stages:
        for mode, rows in runs[stage].items():
            summary[stage][mode] = metrics(task, rows)
    if task == "selective":
        info = [reuse.audit(s) for s in range(TASKS[task])]
    return {"data": info, "training": training, "summary": summary, "runs": runs}


def trajectories(root, dest, rows):
    control = stability.synthetic()
    pool = []
    for mode in factory.MODES:
        for row in rows[mode]:
            folder = root / "eval" / f"selective-{mode}-{row['seed']}" / "reuse"
            entry = earlier.verify_stability(folder, row, read(folder / "stability.json"), control)
            del entry["synthetic"]
            pool.append(entry)
    for name in ("blank", "dense", "constant"):
        assert len({s[name]["input_sha256"] for s in pool}) == 1
    store(
        dest / "stability.json",
        {
            "synthetic": control,
            "runs": pool,
            "unguarded": earlier.bounds(pool),
            "guarded": earlier.bounds(pool, True),
        },
    )


def paired(a, b):
    """Loss A minus B. Resample whole paired fits, holding the validation texts fixed."""
    assert len(a) == len(b) == 8
    delta = np.subtract(a, b)
    boot = np.random.default_rng(8327).choice(delta, size=(20000, len(delta)))
    return {
        "seed_deltas": delta.tolist(),
        "mean": float(delta.mean()),
        "median": float(np.median(delta)),
        "better": int((delta < 0).sum()),
        "additional_mean": float(delta[2:].mean()),
        "paired_seed_interval_95": np.quantile(boot.mean(1), [0.025, 0.975]).tolist(),
    }


def bytes_results(root, doc):
    pool, valid, info = bytes_data.load()
    assert doc["data"] == info
    train = doc["training"]
    rows = doc["runs"]["phase"]
    doc["initial_summary"] = doc["summary"]["phase"]
    scores = {}
    for seed in replicates.SEEDS:
        more = replicates.verify(root, seed)
        for mode in MODES:
            row = more[mode]
            assert row.pop("data") == info and row["seed"] == len(rows[mode])
            evidence = {
                k: row.pop(k)
                for k in (
                    "data_sha256",
                    "labels_sha256",
                    "init",
                    "shared_init",
                    "checks",
                    "tokens",
                    "steps",
                    "last_ce",
                    "gains",
                )
            }
            evidence.update({k: row[k] for k in ("parameters", "weights_sha256")})
            if mode in factory.MODES:
                evidence["trajectory"] = _trajectory(root / "replicates", "bytes", mode, seed, "phase")
            for change in row.get("interventions", {}).values():
                assert change.pop("data") == info
            train[mode].append({"phase": evidence})
            rows[mode].append(row)
        print("verified extra seed", seed, flush=True)
    for seed in range(8):
        for k in ("data_sha256", "tokens", "steps"):
            assert len({train[mode][seed]["phase"][k] for mode in MODES}) == 1
    matches = [overlap.find(pool, valid, seed) for seed in range(8)]
    keep = np.ones(len(valid), dtype=bool)
    for match in matches:
        keep[match["rows"]] = False
    counts = valid[:, 1:].ne(bytes_data.PAD).sum(1).numpy()
    for mode, fits in rows.items():
        values = np.array([r["bytes"]["carry"][WINDOW]["bpb"] for r in fits])
        bits = np.array([[d[WINDOW]["bits"] for d in r["bytes"]["carry"]["documents"]] for r in fits])
        clean = bits[:, keep].sum(1) / counts[keep].sum()
        effect = np.array(
            [
                r["bytes"]["reset"]["256-2048"]["bpb"] - r["bytes"]["carry"]["256-2048"]["bpb"]
                for r in fits
            ]
        )
        scores[mode] = {
            "bpb": values.tolist(),
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),
            "additional_mean": float(values[2:].mean()),
            "carry_effect": float(effect.mean()),
            "carry_improved": int((effect > 0).sum()),
            "no_match_mean": float(clean.mean()),
        }
    doc["summary"]["phase"] = {mode: metrics("bytes", fits) for mode, fits in rows.items()}
    doc["loss"] = scores
    doc["overlap"] = {"matches": matches, "kept": int(keep.sum()), "targets": int(counts[keep].sum())}
    doc["paired"] = {
        mode: {ref: paired(scores[mode]["bpb"], scores[ref]["bpb"]) for ref in MODES if ref != mode}
        for mode in factory.MODES
    }
    doc["paired_interventions"] = {
        mode: {
            setting: paired(
                [r["interventions"][setting]["bytes"]["carry"][WINDOW]["bpb"] for r in rows[mode]],
                scores[mode]["bpb"],
            )
            for setting in intervene.settings(mode)
        }
        for mode in factory.MODES
    }


def summarize(task, doc):
    stage = "reuse" if task == "selective" else "phase"
    rows = doc["runs"][stage]
    result = {}
    for mode in factory.MODES:
        result[mode] = {}
        for setting in intervene.settings(mode):
            pairs = [r for r in rows[mode] if setting in r["interventions"]]
            result[mode][setting] = {
                "seeds": [r["seed"] for r in pairs],
                "before": metrics(task, pairs),
                "after": metrics(task, [r["interventions"][setting] for r in pairs]),
            }
    doc["interventions"] = result
    doc["gains"] = {}
    for mode in factory.MODES:
        doc["gains"][mode] = {}
        for key in ("strength", "focus"):
            g = np.array([item[stage]["gains"][key] for item in doc["training"][mode]])
            doc["gains"][mode][key] = {
                "seeds": len(g),
                "mean": float(g.mean()),
                "min": float(g.min()),
                "max": float(g.max()),
                "layer_means": g.mean((0, 2)).tolist(),
                "mean_within_layer_sd": float(g.std(2).mean()),
            }


def report(root, dest, tasks, preview=False):
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    for task in tasks:
        doc = collect(root, task, not preview)
        if not preview:
            if task == "bytes":
                bytes_results(root, doc)
            if task == "selective":
                trajectories(root, dest, doc["runs"]["reuse"])
            summarize(task, doc)
        if task == "bytes":
            for entries in doc["runs"]["phase"].values():
                for r in entries:
                    for item in (r, *r.get("interventions", {}).values()):
                        for part in item["bytes"].values():
                            del part["documents"]
        store(dest / f"{task}.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, default=DOC)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    p.add_argument(
        "--preview", action="store_true", help="Main scores only, use a temporary destination"
    )
    args = p.parse_args()
    if args.preview and args.dest == DOC:
        p.error("Use a separate --dest for previews")
    report(**vars(args))
