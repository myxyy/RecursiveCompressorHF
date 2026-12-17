"""CPU-only checks for repeated copy evaluation and checkpoint reuse."""

import pytest
import torch

from exp.sync_logkv.stress import Stress

from . import evaluate


class Position(torch.nn.Module):
    """Report the absolute score position, including across chunks."""

    def __init__(self):
        super().__init__()
        self.start = torch.nn.Parameter(torch.zeros(()))

    def step(self, ids, state):
        offset = 0 if state is None else state
        pos = torch.arange(offset, offset + ids.size(1))
        pred = (pos % 10).expand(len(ids), -1)
        return torch.nn.functional.one_hot(pred, 10).float(), offset + ids.size(1)


def test_repeat_chunking_recount_and_archive_checks(monkeypatch, tmp_path):
    case = Stress(999, 17, 10, 10, [(10, 1, 2), (4, 0, 0)] * 21)
    monkeypatch.setattr(evaluate, "CASES", {"repeat": case})
    scores = evaluate.copies(Position(), tmp_path)
    evaluate.verify_copy(tmp_path, scores)
    x, y, pos, chunk = evaluate.examples("repeat", case)
    assert 997 == chunk < x.size(1)
    path = tmp_path / "answers.pt"
    actual = torch.load(path, weights_only=True)["repeat"]
    assert torch.equal(actual, (pos % 10).expand_as(y))
    scores["copy"]["repeat"]["request_exact"] += 1
    with pytest.raises(ValueError, match="Invalid repeat"):
        evaluate.verify_copy(tmp_path, scores)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="archive changed"):
        evaluate.verify_copy(tmp_path, scores)


def test_nonfinite_copy(monkeypatch, tmp_path):
    class Broken(Position):
        def step(self, ids, state):
            logits, next_state = super().step(ids, state)
            logits[0, 0, 1] = torch.nan
            return logits, next_state

    monkeypatch.setattr(evaluate, "CASES", {"repeat": Stress(12, 3, 3, 2, [(2, 0, 0)])})
    with pytest.raises(FloatingPointError):
        evaluate.copies(Broken(), tmp_path)


def test_stages():
    assert evaluate._stage("selective", None, False) == "sync"
    assert evaluate._stage("selective", "reuse", False) == "reuse"
    assert evaluate._stage("dialogue", None, True) == "phase"
    with pytest.raises(ValueError):
        evaluate._stage("bytes", "reuse", False)
    with pytest.raises(ValueError):
        evaluate._stage("selective", None, True)


def test_cache_rejects_different_checkpoint(tmp_path, monkeypatch):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"new weights")
    monkeypatch.setattr(evaluate.factory, "path", lambda *args: weights)
    run = tmp_path / "eval" / "pcfg-base-0" / "phase"
    run.mkdir(parents=True)
    evaluate.store(
        run / "result.json",
        {"task": "pcfg", "mode": "base", "stage": "phase", "seed": 0, "weights_sha256": "old"},
    )
    with pytest.raises(ValueError, match="Conflicting checkpoint"):
        evaluate.evaluate(tmp_path, "pcfg", "base", 0)
