"""Verify saved stack fits against initialization and independent four-head logs."""
from dataclasses import asdict
from functools import cache
from hashlib import sha256
import math

import torch

from exp.ablate_logkv.report import checkpoint
from exp.sync_logkv.train import digest
from . import factory, train


@cache
def _copy_batches(seed, steps):
    # Replay just once per seed across depths. Preserve shapes, not any raw data.
    source = train.batches("selective", seed, "phase", {})
    shapes = []
    for _ in range(steps):
        x, y = next(source)
        assert x.shape == y.shape and y.ne(-100).all()
        shapes.append(x.shape)
    return shapes


def _splits(cfg, log):
    """Recount cumulative micro-batch splits without changing training data."""
    task, stage, mode = cfg["task"], cfg["stage"], cfg["mode"]
    override = cfg["micro_batch"]
    if override is not None:
        assert isinstance(override, int) and override > 0
    if task != "selective" or stage != "phase":
        rows = 32 if stage == "sync" else 16
        chunks = math.ceil(rows / (override or rows))
        for row in log:
            assert row["split_steps"] == (row["step"] if chunks > 1 else 0)
        return cfg["steps"] * chunks
    logged = {r["step"]: r for r in log}
    split = calls = tokens = 0
    for i, (rows, width) in enumerate(_copy_batches(cfg["seed"], cfg["steps"]), 1):
        limit = train.batch_limit(task, stage, mode, torch.empty(rows, width, device="meta"), override)
        assert 0 < limit <= rows and limit * width * cfg["depth"] <= 65536
        split += int(limit < rows)
        calls += math.ceil(rows / limit)
        tokens += rows * width
        if i in logged:
            assert (logged[i]["split_steps"], logged[i]["tokens"]) == (split, tokens)
    return calls


def training(root, task, mode, seed):
    """Return one verified record per training stage. Requires assertions."""
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for auditing")
    result = {}
    for stage in (("phase", "sync") if task == "selective" else ("phase",)):
        path = factory.path(root, task, mode, seed, stage)
        parent = train.reference(task, seed, stage)
        cfg, state, log = checkpoint(path.parent)
        other, _, prior = checkpoint(parent)
        assert (cfg["task"], cfg["mode"], cfg["seed"], cfg["stage"]) == (task, mode, seed, stage)
        assert cfg["reference"] == str(parent) and other["mode"] == "h4"
        assert all(cfg[k] == other[k] for k in ("task", "seed", "stage", "steps", "config"))
        if stage == "phase":
            init, initial = factory.make(task, mode, seed)
            assert cfg["init"] == initial
            # The deepest initialization must contain all shallower tensors unchanged.
            if cfg["depth"] < 8:
                deepest = factory.make(task, "d8", seed)[0].state_dict()
                assert all(torch.equal(v, deepest[k]) for k, v in init.state_dict().items())
            if task == "bytes":
                assert cfg["data"] == other["data"]
            phase = state
        else:
            init = factory.to_sync(mode, phase)
            assert cfg["init"] == result["phase"]["weights_sha256"]
            copied = init.state_dict()
            assert all(torch.equal(copied[k], v) for k, v in phase.items())
            for block in init.blocks:
                assert not block.memory.transition.any() and not block.memory.signal.any()
        assert cfg["depth"] == len(init.blocks) == int(mode[1:]) and init.heads == 4
        assert cfg["config"] == asdict(init.config)
        addresses = [sha256(b.memory.addr.detach().numpy().tobytes()).hexdigest() for b in init.blocks]
        assert cfg["address_init"] == addresses and len(set(addresses)) == cfg["depth"]
        init.load_state_dict(state, strict=True)
        assert all(torch.isfinite(v).all() for v in init.parameters())
        params = sum(p.numel() for p in init.parameters())
        assert params == cfg["parameters"]
        if stage == "sync":
            delta = cfg["depth"] * init.heads * (4 + 4 * init.config.d_model)
            assert params == result["phase"]["parameters"] + delta
        interval = 20 if stage == "sync" else 100
        assert [r["step"] for r in log] == [1] + list(range(interval, cfg["steps"] + 1, interval))
        for row, base in zip(log, prior, strict=True):
            for key in ("step", "count", "tokens", "data_sha256"):
                assert row[key] == base[key], (path, key, row["step"])
            if task == "bytes":
                assert row["labels_sha256"] == base["labels_sha256"]
            assert all(math.isfinite(row[k]) for k in ("loss", "ce", "grad"))
            assert 0 <= row["correct"] <= row["count"] and row["peak"] > 0
            if stage == "sync":
                transition = torch.tensor(row["transition"])
                assert transition.shape == (cfg["depth"], init.heads, 2, 2)
                assert ((transition >= 0) & (transition <= 1)).all()
        if stage == "sync":
            actual = torch.stack([b.memory.transition for b in init.blocks])
            assert torch.equal(actual, transition)
        last = log[-1]
        result[stage] = dict(parameters=params, weights_sha256=digest(path), checks=len(log),
                             steps=last["step"], data_sha256=last["data_sha256"], tokens=last["tokens"],
                             last_ce=last["ce"], split_steps=last["split_steps"],
                             peak_training_bytes=last["peak"], forward_passes=_splits(cfg, log),
                             micro_batch=cfg["micro_batch"], init=cfg["init"],
                             reference_sha256=digest(parent / "final.pt"))
    return result
