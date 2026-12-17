"""Offline checks of saved-run provenance and the shared warmup comparison."""

import json
from dataclasses import asdict
from hashlib import sha256

import pytest
import torch

from . import audit, factory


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
        }
        if sync:
            row["transition"] = torch.zeros(4, 4, 2, 2).tolist()
        rows.append(row)
    return rows


@pytest.mark.parametrize("mode", factory.MODES)
def test_initial_matches_historical_layers(mode):
    _, initial = factory.make("pcfg", mode, 0)
    _, control = factory.previous.make("pcfg", "d4", 0)
    audit._initial("pcfg", mode, 0, {"init": initial}, {"init": control})
    with pytest.raises(AssertionError):
        audit._initial("pcfg", mode, 0, {"init": "wrong"}, {"init": control})


@pytest.mark.parametrize(
    "bad", ["step", "tokens", "count", "split_steps", "data_sha256", "labels_sha256"]
)
def test_rejects_mismatched_minipile_stream(bad):
    rows = [dict(row, labels_sha256="targets") for row in _log(False)[:9]]
    audit._check_log(rows, rows, "bytes", False, 800)
    altered = [dict(row) for row in rows]
    altered[3][bad] = None
    with pytest.raises(AssertionError):
        audit._check_log(altered, rows, "bytes", False, 800)


def test_warmup_flags_roundoff_only_through_step_60():
    sync, reuse = _log(True), _log(True)
    reuse[4]["ce"] = 1.0
    assert audit._warmup(sync, reuse)["exact"]
    reuse[3]["loss"] += 1.0e-7
    reuse[1]["transition"][0][0][1][1] = 0.001
    diff = audit._warmup(sync, reuse)
    assert not diff["exact"] and diff["differing_steps"] == [20, 60]
    assert diff["max_abs"]["loss"] == pytest.approx(1.0e-7)
    assert diff["max_abs"]["transition"] == 0.001
    assert diff["max_abs"]["ce"] == 0.0


def _fixture(root, mode, stage):
    path = factory.path(root, "selective", mode, 0, stage)
    path.parent.mkdir(parents=True)
    sync = stage != "phase"
    if sync:
        phase = factory.path(root, "selective", mode, 0, "phase")
        init = audit.digest(phase)
        m = factory.to_sync(mode, torch.load(phase, weights_only=True)["model"])
    else:
        m, init = factory.make("selective", mode, 0)
    ref = factory.previous.path(factory.previous.ROOT, "selective", "d4", 0, "sync" if sync else stage)
    logs = _log(sync)
    if stage == "reuse":
        logs[-1]["ce"] = 0.5
    addresses = [sha256(b.memory.addr.detach().numpy().tobytes()).hexdigest() for b in m.blocks]
    meta = {
        "mode": "d4" if path == ref else mode,
        "task": "selective",
        "seed": 0,
        "stage": stage,
        "depth": 4,
        "steps": logs[-1]["step"],
        "config": asdict(m.config),
        "micro_batch": None,
        "init": init,
        "parameters": sum(p.numel() for p in m.parameters()),
        "reference": str(ref.parent),
        "address_init": addresses,
    }
    (path.parent / "config.json").write_text(json.dumps(meta))
    (path.parent / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in logs))
    torch.save({"meta": meta, "last": logs[-1], "model": m.state_dict()}, path)


@pytest.mark.parametrize("mode", ["base", "sparse"])
def test_sibling_branches_start_from_same_phase(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(factory.previous, "ROOT", tmp_path / "historical")
    monkeypatch.setattr(audit.stacked, "_copy_batches", lambda seed, steps: [(32, 32)] * steps)
    root = tmp_path / "new"
    for stage in ("phase", "sync"):
        _fixture(root, "base", stage)
        if mode != "base":
            _fixture(root, mode, stage)
    _fixture(root, mode, "reuse")
    if mode == "base":
        # Historical provenance is checked by the depth-study audit in actual runs.
        def historical(root, task, model, seed):
            result = {}
            for stage in ("phase", "sync"):
                path = factory.previous.path(root, task, model, seed, stage)
                meta = json.loads((path.parent / "config.json").read_text())
                result[stage] = {
                    "weights_sha256": audit.digest(path),
                    "parameters": meta["parameters"],
                    "init": meta["init"],
                }
            return result

        monkeypatch.setattr(audit.stacked, "training", historical)
    facts = audit.training(root, "selective", mode, 0)
    assert facts["sync"]["historical"] == (mode == "base")
    assert facts["reuse"]["warmup"]["exact"] and not facts["reuse"]["historical"]
    assert facts["phase"]["weights_sha256"] == facts["sync"]["init"] == facts["reuse"]["init"]
    assert json.loads(json.dumps(facts)) == facts
