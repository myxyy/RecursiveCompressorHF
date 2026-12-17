"""CPU checks for stage separation, prediction archives and dialogue replay."""

import pytest
import torch

from exp.sync_logkv.stress import Stress

from . import evaluate


class Clock(torch.nn.Module):
    """A stand-in for checking streamed predictions through the public harness."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def cuda(self):
        return self

    def step(self, ids, state):
        start = state or 0
        end = start + ids.size(1)
        pred = torch.arange(start, end).expand_as(ids) % 10
        return torch.nn.functional.one_hot(pred, 10).float(), end


@pytest.fixture
def weights(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"paired weights")
    monkeypatch.setattr(evaluate.factory, "path", lambda *args: path)
    monkeypatch.setattr(evaluate.factory, "load", lambda *args: Clock())
    return path


@pytest.mark.parametrize("stage", [None, "reuse", "phase"])
def test_copy_archive_and_recount(tmp_path, monkeypatch, weights, stage):
    case = Stress(12, 17, 10, 35, [(10, 0, 0)] * 20)
    monkeypatch.setattr(evaluate.probes, "CASES", {"repeat": case})
    args = (tmp_path, "selective", "both", 1)
    row = evaluate.evaluate(*args, stage=stage)
    run = tmp_path / "eval" / "selective-both-1" / (stage or "sync")
    assert evaluate.read(run / "result.json") == row
    assert row["parameters"] == 1
    x, y, pos, chunk = evaluate.examples("repeat", case)
    assert x.size(1) > chunk == 997
    path = run / "answers.pt"
    predictions = torch.load(path, weights_only=True)["repeat"]
    assert torch.equal(predictions, (pos % 10).expand_as(y))
    assert evaluate.evaluate(*args, stage=stage) == row
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="archive changed"):
        evaluate.evaluate(*args, stage=stage)
    weights.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="Conflicting checkpoint"):
        evaluate.evaluate(*args, stage=stage)


def test_dialogue_files_and_failed_attempt(tmp_path, monkeypatch, weights):
    args = (tmp_path, "dialogue", "shared", 2)
    run = tmp_path / "eval" / "dialogue-shared-2" / "phase"
    monkeypatch.setattr(evaluate.transfer, "examples", lambda task: (None, {"streams": 32}))
    monkeypatch.setattr(evaluate.stacked, "score", lambda *args: {"gold": {}})
    score = evaluate.evaluate(*args)

    def broken(model, folder):
        (folder / "held.tmp").write_text("partial")
        raise RuntimeError("incomplete generation")

    monkeypatch.setattr(evaluate.stacked, "generate", broken)
    with pytest.raises(RuntimeError, match="incomplete generation"):
        evaluate.evaluate(*args, generation=True)
    assert not (run / "generation.json").exists()
    assert not list(run.rglob("held.*"))

    def generate(model, folder):
        transcript = folder / "held.jsonl"
        transcript.write_text("verified")
        return {"held_sha256": evaluate.digest(transcript)}

    monkeypatch.setattr(evaluate.stacked, "generate", generate)
    generated = evaluate.evaluate(*args, generation=True)
    assert evaluate.read(run / "result.json") == score
    assert evaluate.read(run / "generation.json") == generated
    assert score["weights_sha256"] == generated["weights_sha256"]
    assert "gold" not in generated and "held_sha256" not in score
    assert generated["held_sha256"] == evaluate.digest(run / "held.jsonl")
    verified = []
    monkeypatch.setattr(evaluate, "verify_dialogue", lambda *parts: verified.append(parts))
    assert evaluate.evaluate(*args, generation=True) == generated
    assert verified == [(run, generated)]


def test_protocol_selection(tmp_path):
    assert {"many", "repeat", "copying", "single"} <= evaluate.CASES.keys()
    assert evaluate.CASES["many"].seed != evaluate.CASES["repeat"].seed
    with pytest.raises(ValueError, match="only supported for dialogue"):
        evaluate.evaluate(tmp_path, "pcfg", "strength", 1, generation=True)
    with pytest.raises(ValueError, match="Only selective"):
        evaluate.evaluate(tmp_path, "bytes", "focus", 0, stage="reuse")
