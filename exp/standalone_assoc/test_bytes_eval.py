import json
import math

import pytest
import torch

from exp.standalone_assoc.bytes_eval import evaluate


class Alternating(torch.nn.Module):
    """Predict the opposite bit with probability 3/4 on fresh chunks, 1/4 later."""

    def step(self, x, cache):
        assert not self.training and not torch.is_grad_enabled()
        assert x.size(0) <= 16 and x.size(1) == 256
        assert (x >= 0).all()
        preferred = 1 - x if cache is None else x
        logits = torch.nn.functional.one_hot(preferred, 2).float() * math.log(3)
        return logits, True


def test_shift_carry_padding_and_batch_boundaries():
    lengths = [2049, 257, 258, 1025, 1026] + [2] * 11 + [2049]
    valid = torch.arange(2049).repeat(len(lengths), 1)
    valid = (valid % 2).masked_fill(valid >= torch.tensor(lengths)[:, None], -100)
    scores = evaluate(Alternating(), valid, "cpu")
    json.dumps(scores, allow_nan=False)
    for mode, metrics in scores.items():
        assert len(metrics["documents"]) == 17
        for name in ("0-256", "256-2048", "1024-2048", "0-2048"):
            start, end = map(int, name.split("-"))
            targets, bits = 0, 0
            for length, row in zip(lengths, metrics["documents"]):
                n = max(0, min(length - 1, end) - start)
                fresh = n if mode == "reset" else min(n, max(0, 256 - start))
                b = fresh * math.log2(4 / 3) + (n - fresh) * 2
                assert row[name]["targets"] == n
                assert row[name]["bits"] == pytest.approx(b)
                targets += n
                bits += b
            assert metrics[name]["targets"] == targets
            assert metrics[name]["bits"] == pytest.approx(bits)
            assert metrics[name]["bpb"] == pytest.approx(bits / targets)


def test_short_document_has_no_late_metric():
    valid = torch.full((1, 2049), -100)
    valid[0, :2] = torch.tensor([0, 1])
    scores = evaluate(Alternating(), valid, "cpu")
    assert scores["carry"] == scores["reset"]
    assert scores["carry"]["256-2048"] == dict(targets=0, bits=0.0, bpb=None)


def test_interior_excludes_first_chunk_and_every_prefix():
    valid = (torch.arange(2049) % 2).repeat(2, 1)
    valid[1, 322:] = -100
    scores = evaluate(Alternating(), valid, "cpu")
    assert scores["carry"]["interior"]["targets"] == 7 * 192 + 1
    assert scores["carry"]["interior"]["bpb"] == pytest.approx(2)
    assert scores["reset"]["interior"]["bpb"] == pytest.approx(math.log2(4/3))
