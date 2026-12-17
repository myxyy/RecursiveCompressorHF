"""Validate weights, per-seed scores, state trajectories and paired training inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc.audit import TASKS, read, verify_bytes
from exp.multihead_assoc.evaluate import store
from exp.stacked_assoc import copy_analysis
from exp.stacked_assoc.report import metrics, verify_dialogue, verify_gold
from exp.standalone_assoc import bytes_data
from exp.sync_logkv.train import digest

from . import audit, evaluate, factory, reuse, stability

DOC = Path("doc/experiments/overwrite-assoc-20261217")
BRANCHES = ("sync", "reuse")


def verify_stability(run, row, state, reference):
    for key in ("task", "mode", "seed", "stage", "weights_sha256"):
        assert row[key] == state[key], (run, key)
    assert state["synthetic"] == reference
    assert state["precision"] == "FP32"
    assert state["target"] == state["guarded"]["target"]
    for part in (state, state["guarded"]):
        for name in ("immediate", "delayed"):
            answer = part[name]["answer"]
            assert (
                sum(i == j for i, j in zip(answer, part["target"], strict=True)) == part[name]["correct"]
            )
        for name in ("blank", "dense", "constant"):
            values = part[name]
            assert values["input_sha256"] == state[name]["input_sha256"]
            n = stability.GAP if name == "blank" else stability.DENSE
            assert values["tokens"] == n and values["finite"]
            assert values["cache_bytes"] == 4 * 4288 and len(values["layers"]) == 4
            assert values["slots"] == 512 and values["updates"] == 512 * n
            for layer in values["layers"]:
                for gate in ("keep", "write"):
                    assert 0 <= layer["min_" + gate] <= layer["max_" + gate] <= 1
            for key in (
                "max_abs_slot",
                "max_abs_value",
                "max_envelope_excess",
                "max_scan_residual",
                "max_idle_residual",
                "max_sum_excess",
                "max_untouched_drift",
                "max_accumulated_unit_keep_write",
            ):
                assert values[key] == max(layer[key] for layer in values["layers"])
            for key in (
                "updates",
                "idle",
                "erase_only",
                "unit_keep_positive_write",
                "untouched",
                "slots",
            ):
                assert values[key] == sum(layer[key] for layer in values["layers"])
            if part is state["guarded"]:
                assert values["max_sum_excess"] == values["unit_keep_positive_write"] == 0
    return state


def bounds(rows, guarded=False):
    sets = [s["guarded"] if guarded else s for s in rows]
    result = {
        "models": len(rows),
        "immediate": sum(r["immediate"]["correct"] for r in sets),
        "delayed": sum(r["delayed"]["correct"] for r in sets),
    }
    for name in ("blank", "dense", "constant"):
        streams = [s[name] for s in sets]
        entry = {
            key: sum(r[key] for r in streams)
            for key in ("updates", "untouched", "idle", "erase_only", "unit_keep_positive_write")
        }
        entry.update({k: max(r[k] for r in streams) for k in streams[0] if k.startswith("max_")})
        result[name] = entry
    return result


def copy_errors(run, row):
    saved = torch.load(run / "answers.pt", weights_only=True, map_location="cpu")
    result = {}
    for name in ("many", "repeat", "mixed", "interrupt"):
        case = evaluate.CASES[name]
        x, y, _, _ = evaluate.examples(name, case)
        errors = copy_analysis.analyze(case, x, y, saved[name], detailed=name == "many")
        assert errors["request_exact"] == row["copy"][name]["request_exact"]
        assert errors["series_exact"] == row["copy"][name]["all_exact"]
        result[name] = errors
    return result


def compare_docs(runs, valid):
    # Pair validation texts while keeping the two training seeds fixed.
    counts = valid[:, 1:].ne(bytes_data.PAD).sum(1).numpy()
    indices = np.random.default_rng(812).integers(len(valid), size=(5000, len(valid)))
    bits = {}
    for mode, rows in runs.items():
        bits[mode] = np.array(
            [[d["0-2048"]["bits"] for d in r["bytes"]["carry"]["documents"]] for r in rows]
        )
        for row in rows:
            for part in row["bytes"].values():
                del part["documents"]
    result = {}
    for mode in factory.PAIRED[1:]:
        d = bits[mode] - bits["control"]
        by_doc = d.mean(0)
        dist = by_doc[indices].sum(1) / counts[indices].sum(1)
        result[mode] = {
            "seed_deltas": (d.sum(1) / counts.sum()).tolist(),
            "delta": float(by_doc.sum() / counts.sum()),
            "interval_95": np.quantile(dist, [0.025, 0.975]).tolist(),
        }
    return result


def verify_score(root, task, mode, seed, stage, info, trained, generation):
    run = root / "eval" / f"{task}-{mode}-{seed}" / stage
    row = read(run / "result.json")
    assert (row["seed"], row["task"], row["mode"], row["stage"]) == (seed, task, mode, stage)
    assert all(row[k] == trained[k] for k in ("parameters", "weights_sha256"))
    assert row.get("data") == info
    if task == "selective":
        evaluate.verify_copy(run, row)
        row["errors"] = copy_errors(run, row)
    elif task == "bytes":
        verify_bytes(row, info)
    else:
        verify_gold(task, row)
        if task == "dialogue" and generation:
            gen = read(run / "generation.json")
            assert all(
                row[k] == gen[k]
                for k in ("task", "mode", "seed", "stage", "parameters", "weights_sha256")
            )
            verify_dialogue(run, gen)
            if "source" in gen:
                assert digest(Path(gen["source"])) == gen["source_sha256"]
            row.update(gen)
    if mode == "base" and stage != "reuse":
        prior = read(factory.previous.ROOT / "eval" / f"{task}-d4-{seed}" / "base.json")
        assert row["weights_sha256"] == prior["weights_sha256"]
        if task == "selective":
            assert all(row["copy"][k] == v for k, v in prior["copy"].items())
        else:
            key = "bytes" if task == "bytes" else "gold"
            assert prior[key] == row[key]
    row.pop("data", None)
    return row


def report(root, dest, tasks, *, generation=True, trajectories=True):
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    for task in tasks:
        info = None
        if task == "bytes":
            _, valid, info = bytes_data.load()
        elif task == "selective":
            info = [reuse.audit(s) for s in range(TASKS[task])]
        else:
            _, info = transfer.examples(task)
        stages = BRANCHES if task == "selective" else ("phase",)
        training, runs, summary = {}, {}, {}
        for mode in factory.MODES:
            training[mode] = [audit.training(root, task, mode, seed) for seed in range(TASKS[task])]
        for stage in stages:
            runs[stage], summary[stage] = {}, {}
            for mode, entries in training.items():
                rows = [
                    verify_score(
                        root,
                        task,
                        mode,
                        seed,
                        stage,
                        None if task == "selective" else info,
                        entry[stage],
                        generation,
                    )
                    for seed, entry in enumerate(entries)
                ]
                runs[stage][mode] = rows
                summary[stage][mode] = metrics(task, rows)
                print("verified", task, mode, stage, flush=True)
        doc = {"data": info, "training": training, "summary": summary, "runs": runs}
        if task == "bytes":
            doc["paired"] = compare_docs(runs["phase"], valid)
        store(dest / f"{task}.json", doc)
        if task == "selective" and trajectories:
            synthetic = stability.synthetic()
            pool = []
            for stage in stages:
                for mode, rows in runs[stage].items():
                    for row in rows:
                        run = root / "eval" / f"selective-{mode}-{row['seed']}" / stage
                        state = verify_stability(run, row, read(run / "stability.json"), synthetic)
                        del state["synthetic"]
                        pool.append(state)
            for name in ("blank", "dense", "constant"):
                assert len({r[name]["input_sha256"] for r in pool}) == 1
            store(
                dest / "stability.json",
                {
                    "synthetic": synthetic,
                    "runs": pool,
                    "unguarded": bounds(pool),
                    "guarded": bounds(pool, True),
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, default=DOC)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    p.add_argument("--preview", action="store_true", help="Omit greedy decoding and stability")
    args = p.parse_args()
    report(args.root, args.dest, args.tasks, generation=not args.preview, trajectories=not args.preview)
