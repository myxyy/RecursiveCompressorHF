"""Validate checkpoints and recover scores from the held-key and copy artifacts."""
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from exp.ablate_logkv import report as origin, transfer
from exp.standalone_assoc import train as single
from exp.sync_logkv.train import digest
from exp.trace_logkv.audit import stress
from . import copy_eval, factory, train

TASKS = {"dialogue": 4, "selective": 2, "pcfg": 2, "bytes": 2}
EARLY, LATE = "0-2048", "32768-65536"


def read(path):
    return json.loads(path.read_text())


def training(root, task, mode, seed):
    stages = ("phase", "sync") if task == "selective" else ("phase",)
    result = {}
    for stage in stages:
        parent = train.reference(task, seed, stage)
        path = factory.path(root, task, mode, seed, stage)
        cfg, state, log = origin.checkpoint(path.parent)
        ref, _, prior = origin.checkpoint(parent)
        assert cfg["seed"] == seed and cfg["steps"] == ref["steps"]
        if stage == "phase":
            init, shared = factory.make(task, mode, seed)
            expected = ref.get("shared_init", ref.get("init"))
            assert shared == expected == cfg.get("shared_init", cfg.get("init"))
            assert sha256(init.addr.detach().numpy().tobytes()).hexdigest() == ref["address_init"]
            if task == "bytes":
                assert cfg["data"] == ref["data"]
            source = single.make(task, "full", seed)[0].state_dict()
            for k, p in init.state_dict().items():
                assert torch.equal(source[k].expand_as(p), p), k
            phase_state = state
        else:
            init = factory.to_sync(mode, phase_state)
            if mode != "h1":
                assert cfg["init"] == result["phase"]["weights_sha256"]
            else:
                parent_file = Path(cfg["parent"])
                assert digest(parent_file) == cfg["parent_sha256"]
                margin = torch.load(parent_file, map_location="cpu", weights_only=True)["model"]
                assert all(torch.equal(p, margin[k]) for k, p in phase_state.items())
            assert all(torch.equal(v, init.state_dict()[k]) for k, v in phase_state.items())
        if mode != "h1":
            assert (cfg["task"], cfg["mode"], cfg["stage"]) == (task, mode, stage)
            assert cfg["config"] == asdict(init.config)
        init.load_state_dict(state)
        assert all(torch.isfinite(p).all() for p in init.parameters())
        params = sum(p.numel() for p in init.parameters())
        assert params == cfg.get("parameters", cfg.get("trainable"))
        assert params == ref.get("parameters", ref.get("trainable")) + (int(mode[1:])-1)*97
        assert log[-1]["step"] == cfg["steps"]
        for row, other in zip(log, prior, strict=True):
            for k in ("step", "tokens", "data_sha256", "labels_sha256"):
                if k in other:
                    assert row[k] == other[k], (path, k, row["step"])
            assert all(math.isfinite(row[k]) for k in ("ce", "loss"))
            if task != "bytes":
                assert row.get("count", row.get("digits")) == other.get("count", other.get("digits"))
        result[stage] = dict(parameters=params, steps=cfg["steps"], tokens=log[-1]["tokens"],
                             checks=len(log), data_sha256=log[-1]["data_sha256"],
                             weights_sha256=digest(path), last_ce=log[-1]["ce"],
                             peak_training_bytes=log[-1]["peak"])
    return result


def verify_copy(run, row):
    if row["mode"] == "h1":
        old = copy_eval.archive(row["seed"])
        assert all(row["copy"][k] == v for k, v in old.items())
        saved = {}
    else:
        assert digest(run/"answers.pt") == row["answers_sha256"]
        saved = torch.load(run/"answers.pt", weights_only=True, map_location="cpu")
        assert saved.keys() == copy_eval.CASES.keys()
    for k, case in copy_eval.CASES.items():
        x, y, indices, chunk = copy_eval._examples(k, case)
        assert torch.equal(y, torch.cat(origin.gold("copying" if k == "copying_short" else k, case), 1))
        r = row["copy"][k]
        assert r["input_sha256"] == transfer.sha(x) and r["target_sha256"] == transfer.sha(y)
        assert r["positions_sha256"] == transfer.sha(indices)
        if saved:
            assert r == copy_eval._score(case, x, y, indices, chunk, saved[k])
        elif k.endswith("_short"):
            assert r["all_exact"] == r["n"] and r["prediction_sha256"] == transfer.sha(y.byte())


def verify_gold(run, row, info):
    task, seed, mode = row["task"], row["seed"], row["mode"]
    assert row["data"] == info
    groups = ("by_age_turns",) if task == "dialogue" else ("by_gap", "by_children")
    prefix = "get" if task == "dialogue" else "close"
    for w in (EARLY, LATE):
        v = row["gold"][w]
        assert v[prefix+"_accuracy"] == v[prefix+"_correct"]/v[prefix+"_count"]
        for group in groups:
            for key in ("count", "correct"):
                assert sum(r[key] for r in v[group].values()) == v[prefix+"_"+key]
    if mode == "h1":
        if task == "dialogue":
            assert row["gold"] == read(single.ROOT/f"relay-{seed}.json")["models"]["full"]["gold"]
        else:
            assert row["gold"] == read(single.ROOT/f"pcfg-full-{seed}.json")["gold"]
    if task != "dialogue":
        return
    assert digest(run/"held.jsonl") == row["held_sha256"]
    assert row["replay"]["changed"] == 0
    assert all(row["held"][k] == v for k, v in stress(run/"held.jsonl").items())
    if mode == "h1":
        prior = train.reference(task, seed, "phase")/"dialogue"/"summary.json"
        assert row["held"] == read(prior)["result"]["stress"]
        if seed < 2:
            previous = read(single.ROOT/f"dialogue-full-{seed}.json")["feedback"]
            assert row["feedback"]["transcript_sha256"] == previous["transcript_sha256"]
    f = row["feedback"]
    assert f["converged"] and f["verified_tokens_per_stream"] == 65536
    for w, n in (("early", 2056), ("late", 34975)):
        for v in (f[w], row["paired"][w]):
            assert v["get_count"] == n and v["exact_accuracy"] == v["exact_correct"]/n
    p = row["probe"]
    assert p["get_count"] == 4291 and p["heads"] == len(p["per_head"]) == int(mode[1:])


def verify_bytes(row, meta):
    assert row["data"] == meta
    metrics = row["bytes"]
    assert metrics["carry"]["0-256"] == metrics["reset"]["0-256"]
    if row["mode"] == "h1":
        run = train.reference("bytes", row["seed"], "phase")
        saved = read(run/"checked.json")
        assert all(v == saved[k] for k, v in metrics.items())
    for part in metrics.values():
        docs = part["documents"]
        assert len(docs) == 500 and part["0-2048"]["targets"] == 773987
        for w, m in part.items():
            if w == "documents":
                continue
            n = sum(doc[w]["targets"] for doc in docs)
            bits = math.fsum(doc[w]["bits"] for doc in docs)
            assert n == m["targets"] and abs(bits/n - m["bpb"]) < 1e-10


def verify(root, task, mode, seed, info=None):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    run = root/"eval"/f"{task}-{mode}-{seed}"
    row = read(run/"result.json")
    assert (row["task"], row["mode"], row["seed"]) == (task, mode, seed)
    evidence = training(root, task, mode, seed)
    last = evidence[row["stage"]]
    assert all(row[k] == last[k] for k in ("parameters", "weights_sha256"))
    if task == "selective":
        verify_copy(run, row)
    elif task == "bytes":
        verify_bytes(row, info)
    else:
        verify_gold(run, row, info)
    return row, evidence
