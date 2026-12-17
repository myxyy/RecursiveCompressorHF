"""Recount this study from answer logits and transcripts on CPU."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from exp.streaming.audit import audit_dialogue
from exp.streaming.tasks import EOT, GET, SET, OK, KEYS
from .copy_eval import audit_copy
from .dialogue_eval import _prompts
from models.trace_logkv import TraceConfig
from .train import COPY, batches, initialize, save, schedule_for


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def replay_train(meta, last):
    """Verify input/target hash, measured length bound and fitted clock counts."""
    schedule = schedule_for(meta["task"])
    stream = {k: batches(k, meta["seed"]) for k in schedule}
    digest = hashlib.sha256()
    counts = torch.zeros(meta["config"]["vocab_size"], dtype=torch.long)
    tokens, longest = 0, 0
    for step in range(meta["steps"]):
        x, y = next(stream[schedule[step % len(schedule)]])
        tokens += x.numel()
        longest = max(longest, x.shape[1])
        digest.update(x.numpy().tobytes())
        digest.update(y.numpy().tobytes())
        if step < meta["calibration_batches"]:
            counts += torch.bincount(x.flatten(), minlength=len(counts))
    assert last["data_sha256"] == digest.hexdigest() and last["tokens"] == tokens
    assert longest == last["max_len"] <= 2048
    if meta["config"]["window"]:
        assert counts.tolist() == meta["counts"]
    else:
        assert meta["counts"] is None and not meta["calibration_batches"]


def stress(path):
    """Reconstruct silent keys and answers independently from the logged prompts."""
    correct, gaps = 0, []
    with path.open() as f:
        for replica in range(16):
            prompts = list(_prompts(60000+replica, True))
            held = {p[2] for p in prompts[-8:]}
            assert len(held) == 8 and held.isdisjoint(p[2] for p in prompts[len(KEYS):-8])
            state, pos = {}, 1
            for turn, prompt in enumerate(prompts):
                row = json.loads(next(f))
                assert (row["replica"], row["turn"], row["prompt"]) == (replica, turn, prompt)
                assert row["prediction"] == row["fed"] and row["start"] == pos
                _, op, key = prompt[:3]
                if op == SET:
                    state[key] = (prompt[3], pos+len(prompt))
                answer = [state[key][0] if op == GET else OK, EOT]
                assert answer == row["target"]
                if turn >= len(prompts)-8:
                    assert op == GET
                    gaps.append(pos-state[key][1])
                    correct += row["prediction"] == answer
                pos += len(prompt) + len(row["fed"]) + int(row["externally_inserted_eot"])
                assert row["end"] == pos
        assert not f.read()
    assert min(gaps) >= 32768
    return dict(correct=correct, questions=len(gaps), min_gap=min(gaps), max_gap=max(gaps))


def recount_dialogue(folder, result):
    free = result["free"]
    assert free["seed"] == 50000 and free["mode"] == "free" and free["requested_length"] == 65536
    assert len(free["replicas"]) == 4
    audit = audit_dialogue(folder / "free.jsonl", free)
    for span, row in {**free["windows"], "0-65536": free["overall"]}.items():
        left, right = map(int, span.split("-"))
        part = [w for w in audit["windows"] if left < w["end_position"] <= right]
        for name in ("questions", "correct", "interrupted"):
            assert row[name] == sum(w[name] for w in part)
        assert row["format_errors"] == sum(w["turns"]-w["format_correct"] for w in part)
        assert row["accuracy"] == row["correct"]/row["questions"]
    probes = stress(folder / "stress.jsonl")
    assert all(result["stress"][k] == v for k, v in probes.items())
    return dict(windows=free["windows"], overall=free["overall"], stress=probes,
                get_correct=result["in_domain"]["get_correct"], get_count=result["in_domain"]["get_count"],
                passes=[s["fixed_point_passes"] for s in free["replicas"]])


def audit(run, replay):
    ckpt = run / "final.pt"
    obj = torch.load(ckpt, map_location="cpu", weights_only=True)
    meta, last = obj["meta"], obj["last"]
    assert meta == json.loads((run / "config.json").read_text())
    assert last == json.loads((run / "train.jsonl").read_text().splitlines()[-1])
    assert meta["steps"] == last["step"] and last["max_len"] <= 2048
    if meta["config"]["window"]:
        counts = torch.tensor(meta["counts"])
        assert torch.equal(obj["model"]["reader.active"], 2 * counts <= counts.sum())
    else:
        assert meta["calibration_batches"] == 0 and meta["counts"] is meta["inactive"] is None
        assert not any(k.startswith(("reader.active", "reader.lags.", "reader.ordered_value."))
                       for k in obj["model"])
    torch.manual_seed(meta["seed"])
    model, init_hash = initialize(TraceConfig(**meta["config"]))
    model.load_state_dict(obj["model"], strict=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == meta["parameters"]
    if "shared_init_sha256" in meta:
        assert init_hash == meta["shared_init_sha256"]
    if replay:
        replay_train(meta, last)
    digest = sha(ckpt)
    report = dict(checkpoint_sha256=digest, steps=last["step"], tokens=last["tokens"],
                  parameters=meta["parameters"], peak_bytes=last["peak_bytes"], seconds=last["seconds"],
                  max_length=last["max_len"], data_sha256=last["data_sha256"], inactive=meta["inactive"])
    rows = []
    keys = list(schedule_for(meta["task"]))
    legacy = "shared_init_sha256" not in meta
    if not legacy:
        report.update(shared_init_sha256=init_hash, window=meta["config"]["window"],
                      task=meta["task"], seed=meta["seed"])
    if (legacy and meta["task"] == "joint") or (run / "dialogue-bf16").exists():
        keys.append("dialogue-bf16")
    keys += [k + "-16m" for k in keys if k in COPY and (
        (legacy and meta["seed"] == 0) or (run / (k + "-16m")).exists())]
    for name in keys:
        folder = run / name
        info = json.loads((folder / "summary.json").read_text())
        assert info["checkpoint_sha256"] == digest and info["train"] == meta
        assert info["task"] == name.removesuffix("-16m").removesuffix("-bf16")
        result = info["result"]
        if name == "pcfg":
            from .pcfg_eval import recount_pcfg
            report[name] = dict(in_domain=result["in_domain"], free=recount_pcfg(folder, result))
        elif name.startswith("dialogue"):
            report[name] = recount_dialogue(folder, result)
        else:
            answers = folder / (name + ".pt")
            counted = audit_copy(answers)
            assert result["task"] == info["task"] and result["extended"] == name.endswith("-16m")
            assert counted["historical_inputs_matched"] == (name != "selective-copying-16m")
            for row, saved in zip(counted["rows"], result["rows"], strict=True):
                assert all(row[k] == saved[k] for k in row)
                rows.append(dict(run=run.name, task=name, **row))
    if legacy or (run / "diagnostics.json").exists():
        diag = json.loads((run / "diagnostics.json").read_text())
        assert diag.pop("checkpoint_sha256") == digest
        report["diagnostics"] = diag
    return report, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--replay-train", action="store_true")
    parser.add_argument("--runs", nargs="+", default=[
        "copying-0", "selective-copying-0", "selective-copying-1",
        "dialogue-0", "dialogue-1", "dialogue-2", "joint-0", "joint-1", "joint-2"])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without python -O to enable audit assertions")
    torch.set_num_threads(1)
    reports, rows = {}, []
    for name in args.runs:
        reports[name], observed = audit(args.root / name, args.replay_train)
        rows.extend(observed)
        print(name, "passed", flush=True)
    args.destination.mkdir(exist_ok=True, parents=True)
    save(args.destination / "audit.json", dict(training_replayed=args.replay_train, runs=reports))
    if rows:
        with (args.destination / "copy.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
