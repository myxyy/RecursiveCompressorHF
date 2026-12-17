"""CPU tests for target alignment, paired layouts, stream state and denominators."""
import json

import pytest
import torch

from exp.sync_logkv.stress import Stress
from exp.multihead_assoc import copy_eval as probe


def test_short_layouts_are_paired_and_reproducible():
    a, y, pos, chunk = probe._examples("copying_short", probe.CASES["copying_short"])
    torch.rand(11)  # Global RNG must never affect a probe.
    b, z, idx, step = probe._examples("selective_short", probe.CASES["selective_short"])
    assert torch.equal(y, z) and torch.equal(pos, idx)
    assert (step, chunk) == (2048, 2048)
    assert torch.equal(a[:, :10], y)
    assert torch.equal(b[(0 < b) & (b < 9)].reshape_as(z), z)
    assert not torch.equal(a, b)
    assert torch.equal(b[:, idx], torch.full_like(z, 9))
    assert idx.tolist() == list(range(138, 148))


def test_confirmation_uses_archived_schedule():
    case = probe.CASES["many"]
    x, target, positions, chunk = probe._examples("many", case)
    assert case.seed == 1900771 and chunk == 997
    assert x.shape == (128, 128 * (43 + 20))
    assert positions.numel() == 128 * 10
    chosen = (x > 0) & (x < 9)
    assert torch.equal(x[chosen].reshape_as(target), target)


class Script(torch.nn.Module):
    """A test double that checks the input stream and serves a fixed transcript."""
    def __init__(self, ids, pred):
        super().__init__()
        self.addr = torch.nn.Parameter(torch.zeros(()))
        self.ids, self.pred = ids, pred

    def step(self, ids, state):
        assert not self.training and not torch.is_grad_enabled()
        assert torch.get_float32_matmul_precision() == "highest"
        start = 0 if state is None else state
        stop = start + ids.size(1)
        assert torch.equal(ids, self.ids[:, start:stop])
        output = torch.nn.functional.one_hot(self.pred[:, start:stop], 10)
        return output.float(), stop


def test_interruption_and_scoring_across_chunks(monkeypatch):
    case = Stress(123, 3, 10, 21, [(2, 1, 19), (10, 4, 0), (3, 2, 7)])
    monkeypatch.setattr(probe, "CASES", {"interrupt": case})
    monkeypatch.setattr(probe.old, "CHUNK", 11)
    x, y, positions = case.examples()
    # Requests 1 and 3 interrupted. Wrong values at every non-answer location
    # and three errors across two requests of the same single stream.
    pred = torch.full_like(x, 9)
    pred[:, positions] = y
    pred[0, positions[[1, 2, 7]]] = 0
    model = Script(x, pred)
    prior = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        row = probe.evaluate(model, "cpu")["interrupt"]
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(prior)
    assert json.loads(json.dumps(row, allow_nan=False)) == row
    assert (row["all_exact"], row["n"], row["series_accuracy"]) == (2, 3, 2/3)
    assert row["by_turn"] == [2, 2, 3]
    assert (row["request_exact"], row["requests"], row["request_accuracy"]) == (7, 9, 7/9)
    assert (row["correct"], row["digits"], row["digit_accuracy"]) == (42, 45, 42/45)
    assert row["prediction_sha256"] == probe.sha(pred[:, positions].byte())


def test_nonfinite_predictions_abort(monkeypatch):
    case = Stress(1, 2, 10, 10, [(10, 0, 0)])
    x, _, _ = case.examples()
    monkeypatch.setattr(probe, "CASES", {"single": case})

    class Broken(Script):
        def step(self, ids, state):
            logits, state = super().step(ids, state)
            logits[:, 0] = torch.nan
            return logits, state

    with pytest.raises(FloatingPointError):
        probe.evaluate(Broken(x, x), "cpu")
