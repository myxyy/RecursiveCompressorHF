"""CPU verification of the matched four-layer training runs and their branches."""

import math
from dataclasses import asdict
from hashlib import sha256

import torch

from exp.ablate_logkv.report import checkpoint
from exp.stacked_assoc import audit as stacked
from exp.sync_logkv.train import digest

from . import factory, reuse


def _initial(task, mode, seed, meta, original):
    model, initial = factory.make(task, mode, seed)
    control, common = factory.previous.make(task, "d4", seed)
    assert initial == meta["init"] and common == original["init"]
    state = model.state_dict()
    for name, tensor in control.state_dict().items():
        assert torch.equal(state[name], tensor), name
    return model


def _check_log(log, prior, task, sync, steps):
    interval = 20 if sync else 100
    assert [r["step"] for r in log] == [1, *range(interval, steps + 1, interval)]
    fields = ["step", "count", "tokens", "data_sha256", "split_steps"]
    if task == "bytes":
        fields.append("labels_sha256")
    for row, other in zip(log, prior, strict=True):
        for key in fields:
            assert row[key] == other[key], (key, row["step"])
        assert all(math.isfinite(row[k]) for k in ("loss", "ce", "grad"))
        assert 0 <= row["correct"] <= row["count"] and row["peak"] > 0
        if sync:
            transition = torch.tensor(row["transition"])
            assert transition.shape == (4, 4, 2, 2)
            assert ((transition >= 0) & (transition <= 1)).all()


def _warmup(sync, reuse_log):
    """Separate exact numerical agreement from matching batches and initial state."""
    keys = ("loss", "ce", "grad", "correct", "transition")
    diff = {k: 0.0 for k in keys}
    checked, changed = [], []
    for a, b in zip(sync, reuse_log, strict=True):
        assert a["step"] == b["step"]
        if a["step"] > reuse.WARMUP:
            continue
        checked.append(a["step"])
        if any(a[k] != b[k] for k in keys):
            changed.append(a["step"])
        for k in keys:
            x, y = (torch.tensor(row[k], dtype=torch.float64) for row in (a, b))
            diff[k] = max(diff[k], float((x - y).abs().max()))
    assert checked == [1, 20, 40, 60]
    return {"exact": not changed, "checked": checked, "differing_steps": changed, "max_abs": diff}


def training(root, task, mode, seed):
    """Verify each fitted stage against the matching d4 stream and saved checkpoint."""
    if not __debug__:
        raise RuntimeError("Enable assertions when checking training")
    if mode not in factory.MODES:
        raise ValueError(mode)
    previous = factory.previous
    # The base uses the original d4 phase and sync weights. Check their own
    # provenance before checking the new branch that starts from that phase.
    facts = stacked.training(previous.ROOT, task, "d4", seed) if mode == "base" else {}
    stages = ("phase", "sync", "reuse") if task == "selective" else ("phase",)
    for stage in stages:
        sync = stage != "phase"
        standard = "sync" if sync else stage
        ref = previous.path(previous.ROOT, task, "d4", seed, standard)
        path = factory.path(root, task, mode, seed, stage)
        meta, state, log = checkpoint(path.parent)
        if stage in facts:
            assert path == ref
            original, prior = meta, log
        else:
            original, _, prior = checkpoint(ref.parent)
            assert meta["mode"] == mode and meta["stage"] == stage
            assert meta["reference"] == str(ref.parent)
        assert original["mode"] == "d4" and original["stage"] == standard
        assert (meta["task"], meta["seed"]) == (task, seed)
        for key in ("task", "seed", "steps", "config", "depth", "micro_batch"):
            assert meta[key] == original[key], key
        assert meta["micro_batch"] is None
        if task == "bytes":
            assert meta["data"] == original["data"]
        if not sync:
            model = _initial(task, mode, seed, meta, original)
            phase = state
        else:
            assert meta["init"] == facts["phase"]["weights_sha256"]
            model = factory.to_sync(mode, phase)
            copied = model.state_dict()
            assert all(torch.equal(copied[k], v) for k, v in phase.items())
            for block in model.blocks:
                assert not block.memory.transition.any() and not block.memory.signal.any()
            if stage == "sync":
                standard_log = log
        assert model.heads == model.depth == meta["depth"] == 4
        assert asdict(model.config) == meta["config"]
        addresses = [sha256(b.memory.addr.detach().numpy().tobytes()).hexdigest() for b in model.blocks]
        assert meta["address_init"] == addresses
        model.load_state_dict(state, strict=True)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        params = sum(p.numel() for p in model.parameters())
        assert params == meta["parameters"]
        _check_log(log, prior, task, sync, meta["steps"])
        last = log[-1]
        if sync:
            actual = torch.stack([b.memory.transition for b in model.blocks])
            assert torch.equal(actual, torch.tensor(last["transition"]))
            extra = model.depth * model.heads * (4 + 4 * model.config.d_model)
            assert params == facts["phase"]["parameters"] + extra
        if stage not in facts:
            facts[stage] = {
                "parameters": params,
                "weights_sha256": digest(path),
                "checks": len(log),
                "steps": last["step"],
                "data_sha256": last["data_sha256"],
                "tokens": last["tokens"],
                "last_ce": last["ce"],
                "split_steps": last["split_steps"],
                "peak_training_bytes": last["peak"],
                "forward_passes": stacked._splits(original, prior),
                "micro_batch": meta["micro_batch"],
                "init": meta["init"],
                "reference_sha256": digest(ref),
            }
        facts[stage]["historical"] = path == ref
        if stage == "reuse":
            facts[stage]["warmup"] = _warmup(standard_log, log)
    return facts
