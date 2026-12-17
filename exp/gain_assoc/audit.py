"""Verify the shared initial parameters, training streams and gain trajectories."""

from dataclasses import asdict
from hashlib import sha256

import torch

from exp.ablate_logkv.report import checkpoint
from exp.overwrite_assoc import audit as paired
from exp.stacked_assoc import audit as stacked
from exp.sync_logkv.train import digest

from . import factory

LIMITS = {"strength": 1.0, "focus": 2.0}


def _check_gains(gains, mode):
    assert gains.keys() == LIMITS.keys()
    for name, upper in LIMITS.items():
        values = torch.tensor(gains[name], dtype=torch.float64)
        assert values.shape == (4, 4)
        assert ((values >= 0) & (values <= upper)).all(), name
        if mode == "shared":
            assert (values == values[:, :1]).all(), name
        elif mode in LIMITS and mode != name:
            assert (values == 1).all(), name


def _initial(task, mode, seed, meta, original):
    model, initial = factory.make(task, mode, seed)
    control, common = factory.previous.make(task, "d4", seed)
    assert initial == meta["init"] and common == original["init"]
    state = model.state_dict()
    reference = control.state_dict()
    for name, value in reference.items():
        assert torch.equal(state[name], value), name

    expected = {
        f"blocks.{layer}.memory.{name}_gain"
        for layer in range(4)
        for name in LIMITS
        if mode not in LIMITS or name == mode
    }
    assert state.keys() - reference.keys() == expected
    parameters = dict(model.named_parameters())
    for name in expected:
        assert parameters[name].requires_grad
        assert parameters[name].shape == (1 if mode == "shared" else 4, 1)
    gains = factory.gains(model)
    _check_gains(gains, mode)
    assert all(torch.tensor(values).eq(1).all() for values in gains.values())
    return model


def _warmup(sync_log, reuse_log):
    comparison = paired._warmup(sync_log, reuse_log)
    changed = set(comparison["differing_steps"])
    for name in LIMITS:
        largest = 0.0
        for a, b in zip(sync_log, reuse_log, strict=True):
            if a["step"] not in comparison["checked"]:
                continue
            x, y = (torch.tensor(row["gains"][name], dtype=torch.float64) for row in (a, b))
            if not torch.equal(x, y):
                changed.add(a["step"])
                largest = max(largest, float((x - y).abs().max()))
        comparison["max_abs"][name] = largest
    comparison.update(exact=not changed, differing_steps=sorted(changed))
    return comparison


def training(root, task, mode, seed):
    """Verify all stages against d4 and return JSON-ready evidence."""
    if not __debug__:
        raise RuntimeError("Enable assertions when checking training")
    if mode not in factory.MODES:
        raise ValueError(mode)
    previous = factory.previous
    facts = {}
    stages = ("phase", "sync", "reuse") if task == "selective" else ("phase",)
    for stage in stages:
        sync = stage != "phase"
        standard = "sync" if sync else "phase"
        ref = previous.path(previous.ROOT, task, "d4", seed, standard)
        path = factory.path(root, task, mode, seed, stage)
        meta, state, log = checkpoint(path.parent)
        original, _, prior = checkpoint(ref.parent)
        assert meta["reference"] == str(ref.parent)
        assert original["mode"] == "d4" and original["stage"] == standard
        assert (meta["task"], meta["mode"], meta["seed"], meta["stage"]) == (
            task,
            mode,
            seed,
            stage,
        )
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
        addresses = [
            sha256(b.memory.addr.detach().numpy().tobytes()).hexdigest() for b in model.blocks
        ]
        assert meta["address_init"] == addresses
        model.load_state_dict(state, strict=True)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        params = sum(p.numel() for p in model.parameters())
        assert params == meta["parameters"]
        paired._check_log(log, prior, task, sync, meta["steps"])
        for row in log:
            _check_gains(row["gains"], mode)
        last = log[-1]
        assert factory.gains(model) == last["gains"]
        if sync:
            actual = torch.stack([b.memory.transition for b in model.blocks])
            assert torch.equal(actual, torch.tensor(last["transition"]))
            extra = model.depth * model.heads * (4 + 4 * model.config.d_model)
            assert params == facts["phase"]["parameters"] + extra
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
            "gains": last["gains"],
        }
        if stage == "reuse":
            facts[stage]["warmup"] = _warmup(standard_log, log)
    return facts
