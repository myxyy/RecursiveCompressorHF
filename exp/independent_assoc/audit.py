"""Audit the paired training streams, inherited parameters and evaluation artifacts."""
from dataclasses import asdict
from hashlib import sha256
import math

import torch

from exp.ablate_logkv.report import checkpoint
from exp.multihead_assoc import audit, copy_eval, intervene
from exp.multihead_assoc import factory as shared
from exp.multihead_assoc.audit import read
from exp.sync_logkv.train import digest
from exp.trace_logkv.audit import stress
from . import factory


def training(root, task, mode, seed):
    heads = int(mode[1:])
    result = {}
    for stage in (("phase", "sync") if task == "selective" else ("phase",)):
        path = factory.path(root, task, mode, seed, stage)
        ref = shared.path(shared.ROOT, task, mode, seed, stage)
        cfg, state, log = checkpoint(path.parent)
        other, _, prior = checkpoint(ref.parent)
        for key in ("task", "mode", "seed", "stage", "steps", "config"):
            assert cfg[key] == other[key], (path, key)
        assert (cfg["task"], cfg["mode"], cfg["seed"], cfg["stage"]) == (task, mode, seed, stage)
        if stage == "phase":
            init, initial = factory.make(task, mode, seed)
            assert cfg["init"] == other["init"] == initial
            assert cfg["address_init"] == other["address_init"]
            base = shared.make(task, mode, seed)[0].state_dict()
            for key, p in init.state_dict().items():
                source = base[key]
                copies = p.view(-1, *source.shape)
                assert torch.equal(copies, source.expand_as(copies)), key
            if task == "bytes":
                assert cfg["data"] == other["data"]
            phase = state
        else:
            init = factory.to_sync(mode, phase)
            assert cfg["init"] == result["phase"]["weights_sha256"]
            assert all(torch.equal(init.state_dict()[k], v) for k, v in phase.items())
            assert (state["transition"] >= 0).all() and (state["transition"] <= 1).all()
        assert cfg["address_init"] == sha256(init.addr.detach().numpy().tobytes()).hexdigest()
        assert cfg["config"] == asdict(init.config)
        init.load_state_dict(state)
        assert all(torch.isfinite(v).all() for v in init.parameters())
        params = sum(p.numel() for p in init.parameters())
        extra = 3 * (init.config.d_model + 1) + 1
        if stage == "sync":
            extra += 4 + 4 * init.config.d_model
        assert params == cfg["parameters"] == other["parameters"] + (heads-1) * extra
        for a, b in zip(log, prior, strict=True):
            for key in ("step", "tokens", "count", "data_sha256", "labels_sha256"):
                assert a.get(key) == b.get(key), (path, key, a["step"])
            assert all(math.isfinite(a[k]) for k in ("loss", "ce", "grad"))
        result[stage] = dict(parameters=params, shared_parameters=other["parameters"],
                             steps=cfg["steps"], tokens=log[-1]["tokens"], checks=len(log),
                             data_sha256=log[-1]["data_sha256"], weights_sha256=digest(path),
                             shared_sha256=digest(ref), last_ce=log[-1]["ce"],
                             peak_training_bytes=log[-1]["peak"])
    return result


def verify(root, task, mode, seed, stage, info, adjusted=False):
    run = root / "eval" / f"{task}-{mode}-{seed}"
    if adjusted:
        run = run / "adjusted"
    row = read(run / "result.json")
    assert (row["task"], row["mode"], row["seed"]) == (task, mode, seed)
    assert row["stage"] == ("sync" if task == "selective" else "phase")
    assert row["intervention"] == ("both" if adjusted else "unchanged")
    assert all(row[k] == stage[k] for k in ("weights_sha256", "parameters"))
    if task == "selective":
        audit.verify_copy(run, row)
        assert digest(run / "extra.pt") == row["extra_sha256"]
        saved = torch.load(run / "extra.pt", weights_only=True, map_location="cpu")
        for name, case in intervene.FRESH.items():
            assert row["extra"][name] == copy_eval._score(case, *case.examples(), 997, saved[name])
    elif task == "bytes":
        audit.verify_bytes(row, info)
    else:
        audit.verify_gold(run, row, info)
    return row


def tied(run, row):
    doc = read(run / "result.json")
    for key in ("task", "mode", "seed", "weights_sha256", "data"):
        assert doc[key] == row.get(key)
    assert len(doc["donors"]) == int(row["mode"][1:])
    for h, r in enumerate(doc["donors"]):
        assert h == r["donor"]
        if row["task"] == "dialogue":
            f = run / f"{h}.jsonl"
            assert digest(f) == r["held_sha256"] and r["replay"]["changed"] == 0
            assert all(r["held"][k] == v for k, v in stress(f).items())
        if row["task"] == "selective":
            f = run / f"{h}.pt"
            assert digest(f) == r["answers_sha256"]
            a = torch.load(f, weights_only=True, map_location="cpu")
            case = copy_eval.CASES["many"]
            assert r["many"] == copy_eval._score(case, *copy_eval._examples("many", case), a)
        elif row["task"] == "bytes":
            audit.verify_bytes(dict(row, **r), row["data"])
        else:
            field = "get" if row["task"] == "dialogue" else "close"
            for window in (audit.EARLY, audit.LATE):
                m = r["gold"][window]
                assert m[field+"_count"] == row["gold"][window][field+"_count"]
                assert m[field+"_accuracy"] == m[field+"_correct"] / m[field+"_count"]
    return doc["donors"]
