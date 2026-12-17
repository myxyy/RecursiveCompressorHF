"""Replay training inputs and recount evaluations on CPU for all ROOT/*/final.pt.

The JSON retains the original checkpoint metadata. A missing schedule denotes
standard training. The CSV reports fractions in [0, 1] and leaves unmeasured
fields empty. Copying diagnostics refer to the T=8192 probe.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import torch

from exp.streaming.tasks import VALUES
from . import association, confirm, copy_eval, dialogue, intervene, pcfg, probe, train, variable


HORIZONS = (2048, 8192, 131072)
ADDRESS = ("top1_match", "top1_in_support", "zero_digit_writes", "gate_zero",
           "gate_digits", "gate_markers", "mean_distinct_writes", "mean_distinct_reads",
           "digit_mass", "diag_mass", "diag_fraction")
PCFG = ("pcfg_nll", "early_valid", "late_valid", "late_sentences", "late_legal",
        "gold_late_nll", "gold_late_illegal")
DIALOGUE = ("in_domain", "late", "held", "in_domain_correct", "in_domain_n",
            "late_correct", "late_n", "held_correct", "held_n", "replay_997_changed",
            "replay_997_n", "late_distinct", "late_matched", "late_missing", "late_shared")


def stream_key(meta):
    return meta["task"], meta["seed"], meta.get("schedule", "standard")


def replay(key):
    """Replay once per shared training stream, including every logged prefix."""
    task, seed, schedule = key
    batches = train.training_batches(task, seed, schedule)
    digest = hashlib.sha256()
    tokens = longest = count = 0
    rows = []
    for step in range(1, train.STEPS + 1):
        x, y = next(batches)
        for a in (x, y):
            digest.update(a.numpy().tobytes())
        tokens += x.numel()
        longest = max(longest, x.size(1))
        if task == "dialogue":
            count += int(((y >= VALUES[0]) & (y <= VALUES[-1])).sum())
        elif task == "pcfg":
            count += y.numel()
        else:
            count += int(y.count_nonzero())
        if step == 1 or step % 100 == 0:
            rows.append(dict(step=step, tokens=tokens, count=count, max_len=longest,
                             data_sha256=digest.hexdigest()))
            count = 0
    assert longest <= 2048
    print("replayed", *key, flush=True)
    return rows


def check_model(saved):
    """Validate shared initialization against mild before loading the learned weights."""
    meta = saved["meta"]
    seed, task = meta["seed"], meta["task"]
    model, initial = train.make(meta["variant"], seed, task)
    mild, baseline = train.make("mild", seed, task)
    # PhaseConfig supplies defaults for attributes added after earlier runs.
    assert model.config == type(model.config)(**meta["config"])
    assert sum(p.numel() for p in model.parameters()) == meta["parameters"]
    assert initial == baseline == meta["shared_init"]
    assert hashlib.sha256(model.addr.detach().numpy().tobytes()).hexdigest() == meta["address_init"]
    state = model.state_dict()
    for name, tensor in mild.state_dict().items():
        assert torch.equal(tensor, state[name]), name
    model.load_state_dict(saved["model"], strict=True)
    assert all(p.isfinite().all() for p in model.parameters())
    return model.eval()


def check_copy(run, full):
    """Count direct read/write matches. All-zero writes always count as misses."""
    result = copy_eval.audit(run, full)
    path = copy_eval.destination(run, full) / "predictions.pt"
    obs = torch.load(path, map_location="cpu", weights_only=True)["observations"]
    w = obs["writes"]
    q = obs["reads"].argmax(-1)
    active = w.amax(-1) > 0
    matches = int(((q == w.argmax(-1)) & active).sum())
    support = int((w.gather(-1, q.unsqueeze(-1)) > 0).sum())
    n = q.numel()
    address = result["address"]
    assert n == copy_eval.N * copy_eval.M and address["T"] == copy_eval.PROBE
    assert 0 <= matches <= support <= n - address["zero_digit_writes"]
    address.update(positions=n, top1_matches=matches, top1_supported=support,
                   top1_match=matches / n, top1_in_support=support / n)
    return result


@torch.inference_mode()
def check(run, replayed):
    path = run / "final.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta, last = saved["meta"], saved["last"]
    assert meta == json.loads((run / "config.json").read_text()), run
    logs = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines()]
    assert last == logs[-1] and last["step"] == meta["steps"] == train.STEPS, run
    for log, expected in zip(logs, replayed, strict=True):
        assert all(log[k] == v for k, v in expected.items()), (run, expected["step"])
        assert 0 <= log["correct"] <= log["count"] and log["accuracy"] == log["correct"] / log["count"]
    if meta["variant"] in ("active", "read", "margin"):
        intervene.verify(run, saved)
    model = check_model(saved)
    result = dict(meta=meta, last=last, checkpoint_sha256=copy_eval.sha(path))
    if meta["task"] == "dialogue":
        result["dialogue"] = dialogue.audit(run)
        result["association"] = association.audit(run)
    elif meta["task"] == "pcfg":
        result["pcfg"] = pcfg.audit(run)
    else:
        if model.config.placement == "token":
            values = model.velocities(model.pre(model.emb(torch.arange(10))))
            assert values.shape == (10, 2) and values.isfinite().all()
            result["velocities"] = values.tolist()
        for key, full in (("copy_eval", False), ("full", True)):
            if copy_eval.destination(run, full).exists():
                result[key] = check_copy(run, full)
        if (run / "variable").exists():
            result["variable"] = variable.audit(run)
        if (run / "probe").exists():
            result["probe"] = probe.audit(run)
        if meta["variant"] == "margin":
            result["confirm"] = confirm.audit(run)
        if "full" in result and "copy_eval" in result:
            full_rows = {r["T"]: r for r in result["full"]["rows"]}
            assert all(full_rows[r["T"]] == r for r in result["copy_eval"]["rows"])
    print("checked", run.name, flush=True)
    return run.name, result


def summary(name, item):
    task, seed, schedule = stream_key(item["meta"])
    out = dict(run=name, task=task, variant=item["meta"]["variant"], seed=seed,
               schedule=schedule, train_accuracy=item["last"]["accuracy"])
    copy = item.get("copy_eval", item.get("full"))
    if copy:
        by_t = {row["T"]: row for row in copy["rows"]}
        for t in HORIZONS:
            row = by_t[t]
            out[f"exact_{t}"] = row["exact"] / row["n"]
            out[f"digits_{t}"] = row["digits"] / (row["n"] * copy_eval.M)
        out.update({k: copy["address"][k] for k in ADDRESS})
    if task == "dialogue":
        result = item["dialogue"]
        late = result["windows"]["32768-65536"]
        held, alt = result["stress"], result["replay_997"]
        assoc = item["association"]["late"]
        out.update(late_distinct=assoc["distinct_sum"]/assoc["n"], late_matched=assoc["matched"],
                   late_missing=assoc["groups"]["missing"]["n"], late_shared=assoc["groups"]["shared"]["n"])
        out.update(in_domain=result["get_correct"] / result["get_count"],
                   late=late["accuracy"], held=held["correct"] / held["questions"],
                   in_domain_correct=result["get_correct"], in_domain_n=result["get_count"],
                   late_correct=late["correct"], late_n=late["questions"],
                   held_correct=held["correct"], held_n=held["questions"],
                   replay_997_changed=alt["changed"], replay_997_n=alt["response_tokens"])
    if task == "pcfg":
        result = item["pcfg"]
        early = result["free"]["windows"]["0-2048"]
        late = result["free"]["windows"]["32768-65536"]
        gold = result["gold"]["windows"]["32768-65536"]
        out.update(pcfg_nll=result["in_domain"]["nll"], early_valid=early["valid_sentence_rate"],
                   late_valid=late["valid_sentence_rate"], late_sentences=late["sentence_count"],
                   late_legal=late["model_legal_fraction"], gold_late_nll=gold["nll"],
                   gold_late_illegal=gold["illegal_probability"])
    return out


def generate_replays(root, out, workers=4):
    """CPU-only verification inputs, independent of training/checkpoint availability."""
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    unique = sorted({stream_key(json.loads(path.read_text()))
                     for path in root.glob("*/config.json")})
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads,
                             initargs=(1,)) as pool:
        rows = [{"key": k, "prefixes": r} for k, r in zip(unique, pool.map(replay, unique), strict=True)]
    out.mkdir(parents=True, exist_ok=True)
    train.save(out / "streams.json", rows)


def collect(root, out, workers=4, *, inputs_only=False, reuse_streams=False):
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    root, out = Path(root), Path(out)
    if not reuse_streams:
        generate_replays(root, out, workers)
    if inputs_only:
        return
    runs = [p.parent for p in sorted(root.glob("*/config.json"))]
    if not runs:
        raise FileNotFoundError(f"No checkpoints under {root}")
    keys = [stream_key(json.loads((r / "config.json").read_text())) for r in runs]
    data = json.loads((out / "streams.json").read_text())
    inputs = {tuple(item["key"]): item["prefixes"] for item in data}
    assert set(inputs) == set(keys)
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads,
                             initargs=(1,)) as pool:
        results = dict(pool.map(check, runs, (inputs[k] for k in keys)))
    fields = ["run", "task", "variant", "seed", "schedule", "train_accuracy",
              *(f"{metric}_{t}" for t in HORIZONS for metric in ("exact", "digits")),
              *ADDRESS, *DIALOGUE, *PCFG]
    out.mkdir(parents=True, exist_ok=True)
    train.save(out / "audit.json", results)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary(k, v) for k, v in results.items())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--inputs-only", action="store_true")
    options.add_argument("--reuse-streams", action="store_true")
    collect(**vars(parser.parse_args()))
