"""CPU-only checks of gain histories and matched training provenance."""

import json
from dataclasses import asdict
from hashlib import sha256

import pytest
import torch

from . import audit, factory


def _gains():
    return {name: torch.ones(4, 4).tolist() for name in ("strength", "focus")}


@pytest.mark.parametrize(
    "mode,name,value",
    [
        ("strength", "focus", 0.8),
        ("focus", "strength", 0.8),
        ("shared", "strength", 0.7),
        ("both", "focus", 2.00000001),
        ("both", "strength", 1.00000001),
        ("both", "focus", float("nan")),
        ("both", "strength", -0.01),
    ],
)
def test_invalid_gain(mode, name, value):
    g = _gains()
    audit._check_gains(g, mode)
    g[name][1][3] = value
    with pytest.raises(AssertionError):
        audit._check_gains(g, mode)


@pytest.mark.parametrize("mode", factory.MODES)
def test_common_initialization_and_trainable_shapes(mode):
    _, initial = factory.make("bytes", mode, 1)
    _, control = factory.previous.make("bytes", "d4", 1)
    audit._initial("bytes", mode, 1, {"init": initial}, {"init": control})
    with pytest.raises(AssertionError):
        audit._initial("bytes", mode, 1, {"init": initial}, {"init": "wrong"})


def _log(sync):
    steps, interval = (200, 20) if sync else (1600, 100)
    rows = []
    for step in (1, *range(interval, steps + 1, interval)):
        row = {
            "step": step,
            "count": 100,
            "tokens": step * 1024,
            "correct": 95,
            "data_sha256": sha256(str(step).encode()).hexdigest(),
            "split_steps": 0,
            "ce": 0.01,
            "loss": 0.02,
            "grad": 0.03,
            "peak": 123,
            "gains": _gains(),
        }
        if sync:
            row["transition"] = torch.zeros(4, 4, 2, 2).tolist()
        rows.append(row)
    return rows


def test_warmup_includes_gain_differences():
    sync, reuse = _log(True), _log(True)
    reuse[4]["gains"]["focus"][1][0] = 1.5
    assert audit._warmup(sync, reuse)["exact"]
    reuse[1]["gains"]["strength"][2][1] = 0.75
    reuse[3]["ce"] += 0.012
    diff = audit._warmup(sync, reuse)
    assert not diff["exact"] and diff["differing_steps"] == [20, 60]
    assert diff["max_abs"]["strength"] == 0.25
    assert diff["max_abs"]["focus"] == 0.0


def _save(root, stage, mode):
    source = factory.previous if mode == "d4" else factory
    path = source.path(root, "selective", mode, 0, stage)
    path.parent.mkdir(parents=True)
    sync = stage != "phase"
    if sync:
        phase = source.path(root, "selective", mode, 0, "phase")
        init = audit.digest(phase)
        model = source.to_sync(mode, torch.load(phase, weights_only=True)["model"])
    else:
        model, init = source.make("selective", mode, 0)
    ref = factory.previous.path(
        factory.previous.ROOT, "selective", "d4", 0, "sync" if sync else stage
    )
    logs = _log(sync)
    if mode == "d4":
        for row in logs:
            del row["gains"]
    else:
        with torch.no_grad():
            model.blocks[1].memory.strength_gain[0, 0] = 0.75 if sync else 0.5
        logs[-1]["gains"] = factory.gains(model)
    meta = {
        "mode": mode,
        "task": "selective",
        "seed": 0,
        "stage": stage,
        "depth": 4,
        "steps": logs[-1]["step"],
        "config": asdict(model.config),
        "micro_batch": None,
        "init": init,
        "parameters": sum(p.numel() for p in model.parameters()),
        "reference": str(ref.parent),
        "address_init": [
            sha256(b.memory.addr.detach().numpy().tobytes()).hexdigest() for b in model.blocks
        ],
    }
    (path.parent / "config.json").write_text(json.dumps(meta))
    (path.parent / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in logs))
    torch.save({"meta": meta, "last": logs[-1], "model": model.state_dict()}, path)
    return path


def test_saved_gain_trajectory_and_branch_initialization(tmp_path, monkeypatch):
    monkeypatch.setattr(factory.previous, "ROOT", tmp_path / "historical")
    monkeypatch.setattr(audit.stacked, "_copy_batches", lambda seed, steps: [(32, 32)] * steps)
    for stage in ("phase", "sync"):
        _save(factory.previous.ROOT, stage, "d4")
        _save(tmp_path, stage, "both")
    path = _save(tmp_path, "reuse", "both")
    facts = audit.training(tmp_path, "selective", "both", 0)
    assert facts["phase"]["weights_sha256"] == facts["sync"]["init"] == facts["reuse"]["init"]
    assert facts["reuse"]["warmup"]["exact"]
    assert facts["reuse"]["gains"]["strength"][1][0] == 0.75
    assert json.loads(json.dumps(facts)) == facts
    saved = torch.load(path, weights_only=True)
    saved["model"]["blocks.1.memory.strength_gain"][0, 0] = 0.125
    torch.save(saved, path)
    with pytest.raises(AssertionError):
        audit.training(tmp_path, "selective", "both", 0)
