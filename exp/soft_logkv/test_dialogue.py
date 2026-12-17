import json
from itertools import islice

import pytest
import torch

from exp.streaming.tasks import ASSISTANT, EOT, OK, VALUES
from exp.trace_logkv.dialogue_eval import _prompts, _rows, _sequential
from .dialogue import decode, feedback, run_group


class Toy:
    """Causal replies with unpredictable lengths and earlier-reply dependency."""

    def __init__(self, runaway=False):
        self.runaway = runaway

    def step(self, ids, state=None):
        running = ids.cumsum(1) + (state if state is not None else 0)
        logits = torch.zeros(*ids.shape, 64)
        logits[..., EOT] = 1.
        logits[..., OK] = torch.where((ids == ASSISTANT) & (running % 3 != 0), 2., 0.)
        logits[..., VALUES[3]] = torch.where((ids == OK) & (running % 2 == 0), 3., 0.)
        if self.runaway:
            logits[..., 62] = 4.
        return logits, running[:, -1:]


@pytest.mark.parametrize("chunk", [1, 2, 7, 17, 63, 256])
@pytest.mark.parametrize("stress", [True, False])
@pytest.mark.parametrize("runaway", [False, True])
def test_verified_replies_equal_sequential(chunk, stress, runaway):
    model = Toy(runaway)
    length = None if stress else 129
    def prompts(i):
        p = _prompts(50000+i, stress)
        return islice(p, 17+i) if stress else p
    outputs, counts = decode(model, "cpu", [prompts(i) for i in range(3)], length, chunk)
    assert max(counts) <= chunk+1
    for i, transcript in enumerate(outputs):
        expected = _sequential(model, prompts(i), length, "cpu")
        assert list(_rows(transcript, i)) == list(_rows(expected, i))


def test_full_greedy_path_replay_and_audit(tmp_path):
    path = tmp_path / "trial.jsonl"
    model = Toy()
    result = run_group(model, "cpu", path, 50000, 3, 1024, 127, 2)
    assert result["overall"]["accuracy"] == 0.0
    assert result["overall"]["format_errors"] > 0 and result["audit_passed"]
    check = feedback(model, "cpu", path, 3, 127, 2)
    assert not check["changed"]
    assert check["response_tokens"] == sum(r["model_generated_tokens"] for r in result["replicas"])
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[2]["fed"][0] = 63
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    assert feedback(model, "cpu", path, 3, 31, 3)["changed"] > 0
