import json

import pytest
import torch

from exp.streaming.evaluate import dialogue
from exp.streaming.tasks import ASSISTANT, EOT, OK, GET, SET, VALUES
from exp.trace_logkv.dialogue_eval import _fixed_point, _prompts, _run


class Toy:
    def __init__(self, runaway=False):
        self.runaway = runaway

    def step(self, ids, state=None):
        # Correct format and deliberately wrong GETs. The first draft emits
        # an extra token after the initial draft, forcing another pass before convergence.
        logits = torch.full((*ids.shape, 64), -10.)
        logits[..., EOT] = 1.
        logits[..., OK] = torch.where((ids == ASSISTANT) | (ids == VALUES[0]), 2., 0.)
        if self.runaway:
            logits[..., 63] = 3.
        return logits, None


@pytest.mark.parametrize("runaway", [False, True])
def test_matches_reference_free_trace(tmp_path, runaway):
    model = Toy(runaway)
    path = tmp_path / "trial.jsonl"
    result = _run(model, "cpu", path, 50000, 1, 2048)
    passes = result["replicas"][0]["fixed_point_passes"]
    assert passes is None if runaway else passes is not None and passes > 2
    assert result["audit_passed"] and result["overall"]["accuracy"] == 0.
    dialogue(model, 2048, 1, 50000, "free", tmp_path / "reference.json", "cpu")
    expected = (tmp_path / "reference.jsonl").read_text().splitlines()
    assert list(map(json.loads, path.read_text().splitlines())) == list(map(json.loads, expected))


def test_split_slots_and_pass_budget():
    def decode(passes):
        return _fixed_point(Toy(), _prompts(50000, False), 256, "cpu", chunk=7, max_passes=passes)

    assert decode(2) is None
    turns, passes = decode(12)
    assert 3 <= passes <= 12
    assert all(reply == [OK, EOT] for _, reply, _ in turns)


def test_probe_keys_are_silent():
    prompts = list(_prompts(60000, True))
    initialized = {p[2] for p in prompts[:16] if p[1] == SET}
    held = {p[2] for p in prompts[-8:] if p[1] == GET}
    assert len(held) == 8 and held < initialized
    assert held.isdisjoint(p[2] for p in prompts[16:-8])
    assert sum(len(p) + 1 for p in prompts[16:-8]) >= 32768


@pytest.mark.parametrize("size", [1, 3])
def test_variable_replies_are_not_repaired(tmp_path, size):
    class Variable:
        def step(self, ids, state=None):
            logits = torch.zeros(*ids.shape, 64)
            logits[..., EOT] = 1.
            if size == 3:
                logits[..., OK] = (ids == ASSISTANT) * 2.
                logits[..., VALUES[1]] = (ids == OK) * 2.
            return logits, None

    model = Variable()
    path = tmp_path / "trial.jsonl"
    result = _run(model, "cpu", path, 50000, 1, 128)
    assert result["replicas"][0]["fixed_point_passes"] is not None
    dialogue(model, 128, 1, 50000, "free", tmp_path / "reference.json", "cpu")
    expected = (tmp_path / "reference.jsonl").read_text().splitlines()
    assert result["overall"]["format_errors"] == len(expected)
    assert all(len(json.loads(line)["prediction"]) == size for line in expected)
    assert list(map(json.loads, path.read_text().splitlines())) == list(map(json.loads, expected))
