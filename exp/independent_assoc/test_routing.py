import json

import pytest
import torch

from exp.streaming.tasks import ASSISTANT, BOS, EOT, GET, KEYS, OK, SET, USER, VALUES
from . import factory, routing


def test_l1_and_zero_writes():
    read = torch.tensor([[.75, .25], [.5, .5]])
    alt = torch.tensor([[0., 1.], [.5, .5]])
    write = torch.tensor([[0., 0.], [.25, 0.], [0., 0.]])
    other = torch.tensor([[.5, 0.], [0., .25], [0., 0.]])
    assert routing._diff((read, write), (alt, other)) == pytest.approx(
        dict(read_tv=.375, write_l1=1/3, read_argmax_change=.5, write_argmax_change=2/3))


def test_dialogue_uses_only_key_reads_and_set_values():
    x = torch.tensor([[BOS, USER, SET, KEYS[0], VALUES[1], EOT, ASSISTANT, OK, EOT,
                       USER, GET, KEYS[0], EOT, ASSISTANT, VALUES[1], EOT]])
    valid = torch.ones_like(x, dtype=torch.bool)
    read, write = routing._masks("dialogue", x, valid)
    assert read.nonzero().tolist() == [[0, 11]]
    assert write.nonzero().tolist() == [[0, 4]]
    model = factory.make("dialogue", "h2", 0)[0]
    result = routing.evaluate(model, "dialogue", (x, valid), chunk=1)
    assert result["read_count"] == result["write_count"] == 1
    assert result["recipients"] == dict.fromkeys(result["recipients"], 0.)
    assert result["across_heads"]["read_tv"] > 0


def test_intervention_fresh_copies_and_recipient_average():
    model = factory.make("pcfg", "h4", 0)[0]
    with torch.no_grad():
        model.phase_actions.weight.zero_()
        model.phase_actions.bias.copy_(torch.tensor([20., 0., 0., 0., 20., 0.]*2))
    original = model.phase_actions.bias.clone()
    x = torch.arange(33)[None, :]
    data = x, x < 31
    row = routing.evaluate(model, "pcfg", data, chunk=11)
    json.dumps(row, allow_nan=False)
    assert (row["read_count"], row["write_count"]) == (31, 31)
    assert [r["donor"] for r in row["donors"]] == [0, 1, 2, 3]
    assert row["recipients"]["read_tv"] > 0 and row["recipients"]["write_l1"] > 0
    for r in row["donors"]:
        for key, val in r["recipients"].items():
            assert r["all_heads"][key] == pytest.approx(.75*val)
    assert model.phase_actions.bias.equal(original)
