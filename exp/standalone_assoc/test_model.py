"""Check temporal isolation, training, cache semantics and the early-label probe."""
import random

import pytest
import torch
from torch.nn import functional as F

from exp.streaming import tasks
from .oracle import evaluate
from .test_oracle import Scripted
from .train import immediate, make


@pytest.mark.parametrize("mode", ["point_no", "self_no", "full_no", "relay", "content", "point", "self", "full"])
def test_forward_step_and_causality(mode):
    model = make("bytes", mode, 0)[0].eval()
    x = torch.randint(0, 256, (2, 41))
    with torch.inference_mode():
        direct = model(x).logits
        parts, state = [], None
        for b in x.split([4, 1, 9, 10, 17], dim=1):
            out, state = model.step(b, state)
            parts.append(out)
        torch.testing.assert_close(torch.cat(parts, dim=1), direct, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(model(x[:, :19]).logits, direct[:, :19], rtol=2e-4, atol=2e-5)
    result = model(x[:, :-1], labels=x[:, 1:])
    result.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if mode.endswith("_no"):
        assert not hasattr(model, "addr") and result.aux is None and state[1] is None


def test_no_other_temporal_path():
    x = torch.tensor([[2, 7, 3, 5, 1], [3, 1, 6, 3, 1]])
    point = make("dialogue", "point", 1)[0]
    control = make("dialogue", "point_no", 1)[0]
    with torch.no_grad():
        out = control(x).logits
        torch.testing.assert_close(out[0, -1], out[1, -1])
        point.out.weight.zero_()
        torch.testing.assert_close(out, point(x).logits)


def test_relay_delay_and_cache():
    model = make("dialogue", "relay", 1)[0].eval()
    plain = make("dialogue", "point", 1)[0].eval()
    x = torch.randint(0, 64, (2, 26))
    with torch.no_grad():
        torch.testing.assert_close(plain(x).logits, model(x).logits)
        model.taps[:, 0, 1] = 1.
        z = model.emb(x)
        base, _ = plain._memory(z, None, None, z)
        actual, _ = model._memory(z, None, None, z)
        torch.testing.assert_close(actual, base + F.pad(base[:, :-2], (0, 0, 2, 0)))
        a, state = model.step(x[:, :13])
        b, _ = model.step(x[:, 13:], state)
        torch.testing.assert_close(torch.cat((a, b), 1), model(x).logits, rtol=2e-4, atol=2e-5)


def test_immediate_targets_and_window_assignment():
    x, y = tasks.batch("dialogue", 512, 2, random.Random(123))
    moved = immediate(x, y)
    assert (moved != -100).sum() == (y != -100).sum()
    is_value = (y >= tasks.VALUES[0]) & (y <= tasks.VALUES[-1])
    assert (moved[is_value] == -100).all()
    boundary = int(is_value.nonzero()[0, 1])
    model = Scripted(x, F.one_hot(moved.clamp_min(0), tasks.VOCAB).float())
    window = f"{boundary}-512"
    row = evaluate(model, "dialogue", (x, y, None), "cpu", windows=((boundary, 512),),
                   chunk=17, immediate=True)[window]
    assert row["get_correct"] == row["get_count"] == int(is_value[:, boundary:].sum())
    assert not any(k.startswith("complete_") for k in row)


def test_content_state_excludes_phase():
    model = make("dialogue", "content", 0)[0]
    assert not any("phase" in k for k, _ in model.named_parameters())
    x = torch.arange(32).unsqueeze(0)
    _, (_, state) = model.step(x)
    slots, previous = state
    assert slots.shape == (1, 1, 32, 32) and previous.shape == (1, 1, 32)
