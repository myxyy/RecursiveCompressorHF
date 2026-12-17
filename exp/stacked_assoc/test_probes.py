"""Small oracle checks for the controlled depth and command diagnostics."""
import random

import pytest
import torch

from exp.streaming import tasks
from . import commands, factory, nesting


@pytest.mark.parametrize("depth", range(1, 9))
def test_matching_and_held_interior(depth):
    x, y = nesting.cases(depth, groups=3)
    assert x.shape == (12, 18)
    assert y.shape == (12, depth)
    assert torch.equal(x[:, 1], torch.tensor(tasks.OPEN).repeat(3))
    assert torch.equal(y[:, -1], torch.tensor(tasks.CLOSE).repeat(3))
    assert torch.equal(y, x[:, 1:depth+1].flip(1) + tasks.CLOSE[0] - tasks.OPEN[0])
    assert torch.equal(x[:, 19-depth:], y[:, :-1])
    # All four types are tried in the exact same interior.
    inner = x[:, 2:].reshape(3, 4, 16)
    assert inner.eq(inner[:, :1]).all()
    for prefix, outer in zip(x, y[:, -1], strict=True):
        grammar = tasks.Grammar()
        ok = all(grammar.accept(int(id_)) for id_ in [*prefix[1:], outer, tasks.END])
        assert ok == (depth <= 4)


def test_key_context_tags_across_chunks():
    model, _ = factory.make("dialogue", "d2", 0)
    ids, _ = tasks.batch("dialogue", 1061, 2, random.Random(81))
    result = commands.probe(model, ids)
    n = int((ids == tasks.ASSISTANT).sum())
    assert 0 < result["get_count"] < n
    assert n == result["set_count"] + result["get_count"]
    assert result["layers"][0]["mean_tv"] == 0
    assert result["layers"][1]["mean_tv"] > 0
