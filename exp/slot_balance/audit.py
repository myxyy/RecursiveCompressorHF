"""Recount the collision study from saved model checkpoints, dialogues and logits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import median

import torch

from exp.soft_logkv import dialogue, selective
from exp.soft_logkv.train import make as previous_make
from .train import VARIANTS, STEPS, BalancedConfig, make, save

PRIMARY = tuple(v for v in VARIANTS if v != "mild") + ("post",)
SECONDARY = ("base", "mi", "mi-cut")
TRANSFER = (*SECONDARY, "all", "mild")
JOBS = ([("dialogue", v, s) for v in PRIMARY for s in range(4)] +
        [("dialogue", v, s) for v in SECONDARY for s in range(4, 8)] +
        [("dialogue", v, s) for v in ("mild", "mild-post") for s in range(8)] +
        [("selective", v, s) for v in TRANSFER for s in range(2)])


def read(path):
    return json.loads(path.read_text())


def held_stats(rows):
    fields = ("strength", "read", "survival", "later_writes", "value_survival",
              "non_value_survival", "value_mass", "non_value_mass")
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), matching=sum(r["same"] for r in rows),
                collided=sum(r["collided"] for r in rows),
                unmodified=sum(r["later_writes"] == 0 for r in rows),
                **{k: median(x[k] for x in rows) for k in fields})


def verify_dialogue(run):
    result = dialogue.audit(run)
    diag = read(run/"diagnostics.json")
    assert diag["checkpoint_sha256"] == selective.sha(run/"final.pt")
    assert diag["raw_sha256"] == result["raw_sha256"]
    assert diag["replay_997"]["response_tokens"] == result["feedback"]["free"]["response_tokens"]
    assert result["stress"]["questions"] == 128 and result["get_count"] == 4131
    held = diag.pop("held")
    assert len(held) == 128 and sum(x["correct"] for x in held) == result["stress"]["correct"]
    assert all(0 <= x["survival"] <= 1 for x in held)
    top = diag["initial"]["top"]
    assert len(top) == 16 and all(len(s) == 16 for s in top)
    assert diag["initial"]["distinct"] == [len(set(x)) for x in top]
    for x in held:
        assert top[x["replica"]][diag["initial"]["keys"].index(x["key"])] == x["slot"]
    diag["held_summary"] = dict(total=held_stats(held),
                                correct=held_stats([x for x in held if x["correct"]]),
                                wrong=held_stats([x for x in held if not x["correct"]]))
    mid = diag["midstream"]
    assert mid["n"] == result["overall"]["questions"]
    assert mid["key_collision_rate"] == sum(mid["per_key_collisions"])/(mid["n"]*16)
    assert 1 <= mid["mean_distinct"] <= 16 and 0 <= mid["mean_active_slots"] <= 4
    assert 0 <= mid["pair_collision_rate"] <= mid["key_collision_rate"] <= 1
    assert mid["zero_writes"] == 0
    conditional = read(run/"conditional.json")
    for name, ref in (("overall", result["overall"]), ("late", result["windows"]["32768-65536"])):
        rows = conditional[name].values()
        assert sum(x["n"] for x in rows) == ref["questions"]
        assert sum(x["correct"] for x in rows) == ref["correct"]
    assert conditional["overall"]["shared"]["n"]/mid["n"] == mid["queried_collision_rate"]
    return dict(result=result, diagnostics=diag, conditional=conditional)


def verify_selective(run):
    result = selective.audit(run)
    path = run/"selective/predictions.pt"
    raw = torch.load(path, map_location="cpu", weights_only=True)
    reads = raw["observations"]["reads"].argmax(-1)
    distinct = 1 + reads.sort(-1).values.diff(dim=-1).ne(0).sum(-1)
    histogram = torch.bincount(distinct, minlength=11).tolist()
    assert histogram[1] == result["address"]["all_10_reads_same"]
    assert sum(histogram) == 256 and not histogram[0]
    return dict(result=result, raw_sha256=selective.sha(path), distinct_read_histogram=histogram)


def check(root, task, variant, seed):
    name = f"{task}-{variant}-{seed}"
    run = root / name
    saved = torch.load(run/"final.pt", map_location="cpu", weights_only=True)
    meta, last = saved["meta"], saved["last"]
    assert meta == read(run/"config.json")
    previous = task == "dialogue" and variant in ("base", "post") and seed < 4
    assert meta["variant"] == ("tied4" if previous and variant == "base" else variant)
    assert (meta["task"], meta["seed"]) == (task, seed)
    logs = [json.loads(line) for line in (run/"train.jsonl").read_text().splitlines()]
    assert last == logs[-1] and last["step"] == meta["steps"] == STEPS
    assert [z["step"] for z in logs] == [1, *range(100, STEPS+1, 100)]
    replay = read(root/f"inputs-{task}-{seed}.json")
    assert set(replay) == {"tokens", "max_len", "data_sha256"}
    assert all(last[k] == v for k, v in replay.items()) and last["max_len"] <= 2048
    model, init = make({"post": "cut", "mild-post": "mild"}.get(variant, variant), seed, task)
    expected = replace(model.config, threshold=.1) if variant == "mild-post" else model.config
    assert expected == BalancedConfig(**meta["config"])
    assert sum(p.numel() for p in model.parameters()) == meta["parameters"]
    old, old_init = previous_make(task, "tied4", seed)
    assert meta["shared_init"] == (old_init if previous else init)
    addr = model.addr.detach()
    if not previous:
        assert hashlib.sha256(addr.numpy().tobytes()).hexdigest() == meta["address_init"]
    for k, p in model.state_dict().items():
        if k == "addr" and model.config.orthogonal:
            torch.testing.assert_close(p @ p.T / p.size(1), torch.eye(p.size(0)), atol=2.e-6, rtol=0.)
        else:
            assert torch.equal(p, old.state_dict()[k]), (name, k)
    model.load_state_dict(saved["model"], strict=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    if variant in ("post", "mild-post"):
        trained_variant = "base" if variant == "post" else "mild"
        parent = root/f"dialogue-{trained_variant}-{seed}"/"final.pt"
        assert selective.sha(parent) == meta["parent_sha256"]
        old = torch.load(parent, map_location="cpu", weights_only=True)
        assert last == old["last"]
        assert all(torch.equal(v, old["model"][k]) for k, v in saved["model"].items())
    details = verify_dialogue(run) if task == "dialogue" else verify_selective(run)
    record = dict(meta=meta, last=last, checkpoint_sha256=selective.sha(run/"final.pt"),
                  training=[{k: z.get(k) for k in ("step", "accuracy", "loss", "ce", "aux")} for z in logs],
                  **details)
    print(name, "checked", flush=True)
    return name, record


def summary(runs):
    for task, v, s in JOBS:
        if task != "dialogue":
            continue
        item = runs[f"{task}-{v}-{s}"]
        result, diag = item["result"], item["diagnostics"]
        z = diag["midstream"]
        held = diag["held_summary"]["total"]
        late = result["windows"]["32768-65536"]
        stress = result["stress"]
        yield dict(variant=v, seed=s, distinct=z["mean_distinct"], collision=z["key_collision_rate"],
                   late=late["accuracy"], held=stress["correct"]/stress["questions"],
                   late_correct=late["correct"], late_n=late["questions"],
                   held_correct=stress["correct"], held_n=stress["questions"],
                   in_domain=result["get_correct"]/result["get_count"],
                   initial_distinct=diag["initial"]["median_distinct"],
                   pair_collision=z["pair_collision_rate"], read_match=z["read_match_rate"],
                   active=z["mean_active_slots"], write=z["median_strength"],
                   held_survival=held["survival"], held_untouched=held["unmodified"],
                   **{f"{label}_{field}": n for label, row in item["conditional"]["late"].items()
                      for field, n in row.items()})


def collect(root, out, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(check, root, *job) for job in JOBS]
        runs = dict(f.result() for f in futures)
    assert len(runs) == len(JOBS) == 82
    out.mkdir(parents=True, exist_ok=True)
    save(out/"audit.json", dict(steps=STEPS, runs=runs))
    rows = list(summary(runs))
    with (out/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    collect(args.root, args.out, args.workers)
