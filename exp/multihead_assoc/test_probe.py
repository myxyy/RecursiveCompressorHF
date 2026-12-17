import json

import pytest
import torch
from torch import nn

from exp.streaming.tasks import ASSISTANT, BOS, EOT, GET, KEYS, OK, SET, USER, VALUES, VOCAB
from .probe import evaluate


def fixture_data():
    tokens, labels = [BOS], []
    for op in (SET, GET):
        for key, value in zip(KEYS[:2], VALUES[:2]):
            prompt = [USER, op, key] + ([value] if op == SET else []) + [EOT, ASSISTANT]
            answer = [OK if op == SET else value, EOT]
            tokens.extend(prompt + answer)
            labels.extend([-100] * len(prompt) + answer)
    return torch.tensor([tokens[:-1]]).repeat(5, 1), torch.tensor([labels]).repeat(5, 1), None


class Dummy(nn.Module):
    def __init__(self, labels, *, single=False, fail=False):
        super().__init__()
        if not single:
            self.heads = 2
        self.labels = labels[:1]
        self.out = nn.Linear(4, 1, bias=False)
        self.out.weight.data.fill_(1.)
        self.fail = fail

    def step(self, x, cache, diag=None):
        if self.fail and (self.out.weight == 0).any():
            raise RuntimeError("masked pass failed")
        start = cache or 0
        end = start + x.size(1)
        if diag is not None:
            read = torch.zeros(*x.shape, 2, 32)
            read[:, :, 0, 0] = (x != KEYS[1]).float()
            read[:, :, 0, 1] = (x == KEYS[1]).float()
            read[:, :, 1, 2:4] = .5
            u = torch.zeros_like(read)
            u[:, :, :, 0] = ((x == VALUES[0]) | (x == VALUES[1])).unsqueeze(-1) * .75
            if not hasattr(self, "heads"):
                u, read = u[:, :, 0], read[:, :, 0]
            diag.append((u, read))
        logits = torch.zeros(*x.shape, VOCAB)
        logits[..., OK] = 1.
        for i, val in enumerate(VALUES[:2]):
            logits[..., val] = (self.labels[:, start:end] == val) * self.out.weight[:, 2*i:2*i+2].sum()
        return logits, end


@pytest.mark.parametrize("chunk", [1, 7, 39])
def test_heads_at_key_locations_and_mask_restoration(chunk):
    data = fixture_data()
    model = Dummy(data[1])
    stats = evaluate(model, "cpu", data=data, streams=5, length=data[0].size(1), chunk=chunk)
    json.dumps(stats, allow_nan=False)
    assert stats["get_count"] == stats["get_correct"] == stats["set_count"] == 10
    assert stats["all_off_accuracy"] == 0
    assert stats["distinct_dominant_tuples"] == 2
    a, b = stats["per_head"]
    assert a["distinct_dominant_slots"] == 2 and b["distinct_dominant_slots"] == 1
    assert a["mean_peak_read"] == 1 and b["mean_peak_read"] == .5
    for head in (a, b):
        assert head["without_correct"] == 5 and head["accuracy_drop"] == .5
        assert head["mean_set_write"] == .75 and head["dominant_agreement"] == 1
    assert model.out.weight.eq(1.).all()


def test_legacy_head_and_early_abort():
    data = fixture_data()
    args = dict(data=data, streams=1, length=data[0].size(1))
    stats = evaluate(Dummy(data[1], single=True), "cpu", **args)
    assert stats["heads"] == 1 and stats["all_off_accuracy"] == 0
    assert stats["per_head"][0]["accuracy_drop"] == 1
    model = Dummy(data[1], fail=True)
    with pytest.raises(RuntimeError, match="masked pass failed"):
        evaluate(model, "cpu", **args)
    assert model.out.weight.eq(1.).all()
