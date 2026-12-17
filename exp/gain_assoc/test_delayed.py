"""Tiny CPU forks check shared state, replayed streams and one-step unfreezing."""

import json
import random
from hashlib import sha256

import numpy as np
import pytest
import torch

from exp.streaming import tasks

from . import delayed as d


def test_rng_round_trip(tmp_path):
    start = d._rng("cpu")
    file = tmp_path / "rng.pt"
    d._save(file, start)
    try:
        expected = (random.random(), np.random.rand(), torch.rand(1).item())
        d._restore_rng(torch.load(file, weights_only=True), "cpu")
        assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected
    finally:
        d._restore_rng(start, "cpu")


def _small(monkeypatch):
    monkeypatch.setattr(d, "FORK", 1)
    monkeypatch.setattr(d, "STEPS", 2)
    stream = sha256()
    batches, reference = [], []
    gen = torch.Generator().manual_seed(26)
    for step in (1, 2):
        x = torch.randint(64, (3, 19), generator=gen)
        y = torch.full_like(x, tasks.VALUES[0])
        for t in x, y:
            stream.update(t.numpy().tobytes())
        reference.append(
            {
                "step": step,
                "tokens": x.numel() * step,
                "count": y.numel(),
                "data_sha256": stream.hexdigest(),
                "split_steps": 0,
            }
        )
        batches.append((x, y))
    monkeypatch.setattr(d.train, "batches", lambda *args: iter(batches))
    _, initial = d.factory.make("dialogue", "both", 0)
    identity = {"seed": 0, "mode": "both", "task": "dialogue", "stage": "phase", "init": initial}
    return identity, reference


def test_shared_adam_and_prefix(tmp_path, monkeypatch):
    identity, reference = _small(monkeypatch)
    for branch in ("fork", *d.BRANCHES):
        d._fit(tmp_path, 0, branch, identity, reference, "cpu")
    fork = d.path(tmp_path, 0, "fork")
    saved = torch.load(fork, weights_only=True)
    d._check_fork(saved)
    groups = saved["optimizer"]["param_groups"]
    assert not set(groups[1]["params"]) & saved["optimizer"]["state"].keys()
    f, _, fixed = d.checkpoint(d.path(tmp_path, 0, "fixed").parent)
    a, _, delayed = d.checkpoint(d.path(tmp_path, 0, "delayed").parent)
    assert f["fork_sha256"] == a["fork_sha256"] == d.digest(fork)
    assert fixed[:1] == delayed[:1] == saved["log"]
    # Predictions at the first continuation step are identical. Only the
    # delayed branch has a nonzero gain update at the end of that step.
    assert fixed[1]["loss"] == delayed[1]["loss"]
    assert fixed[1]["gains"] == saved["last"]["gains"] != delayed[1]["gains"]
    assert fixed[1]["data_sha256"] == delayed[1]["data_sha256"] == reference[-1]["data_sha256"]
    assert fixed[1]["lr"] == delayed[1]["lr"] == d.train.rates(2, 2, False)[0]
    # For this two-update test, replace the CUDA log-count convention only.
    monkeypatch.setattr(d.paired, "_check_log", lambda *args: None)
    monkeypatch.setattr(d, "_reference", lambda *args: (identity, reference))
    monkeypatch.setattr(d.evaluate.transfer, "examples", lambda task: (None, {"test": True}))
    for branch in d.BRANCHES:
        row = d._check(tmp_path, 0, branch, identity, reference)
        counts = {
            "get_count": 2,
            "get_correct": 1,
            "get_accuracy": 0.5,
            "by_age_turns": {"a": {"count": 2, "correct": 1}},
        }
        row.update(data={"test": True}, gold={"0-2048": counts, "32768-65536": counts})
        d.store(d.path(tmp_path, 0, branch).parent / "result.json", row)
    rows = d.verify(tmp_path, 0)
    assert json.loads(json.dumps(rows)) == rows
    assert rows["delayed"]["gain_updates"] == 1 and rows["fixed"]["gain_updates"] == 0
    saved["optimizer"]["state"][groups[1]["params"][0]] = {"step": torch.tensor(1)}
    with pytest.raises(AssertionError):
        d._check_fork(saved)


def test_invalid_stream_rejected_before_checkpoint(tmp_path, monkeypatch):
    identity, reference = _small(monkeypatch)
    reference[0]["data_sha256"] = "obsolete"
    with pytest.raises(AssertionError):
        d._fit(tmp_path, 0, "fork", identity, reference, "cpu")
    assert not d.path(tmp_path, 0, "fork").exists()
