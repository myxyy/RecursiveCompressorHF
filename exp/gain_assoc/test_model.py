"""Regression tests for initialization, bounded gains and causal state."""

import pytest
import torch

from exp.overwrite_assoc import factory as baseline
from models.gain_assoc import MODES, GainAssoc
from models.phase_logkv import configuration

from . import factory, train


def build(mode, sync=False, guard=False):
    torch.manual_seed(74)
    cfg = configuration("margin" if sync else "contextual", 10)
    return GainAssoc(cfg, depth=2, mode=mode, sync=sync, guard=guard)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("sync", [False, True])
@torch.inference_mode()
def test_initial_motion_equivalence(mode, sync):
    ref, _ = baseline.make("selective", "motion", 18)
    model, _ = factory.make("selective", mode, 18)
    if sync:
        ref = baseline.to_sync("motion", ref.state_dict())
        model = factory.to_sync(mode, model.state_dict())
    count = sum(p.numel() for p in model.parameters())
    extra = {"both": 32, "strength": 16, "focus": 16, "shared": 8}
    assert count == sum(p.numel() for p in ref.parameters()) + extra[mode]
    ids = torch.randint(10, (2, 42))
    torch.testing.assert_close(model.step(ids), ref.step(ids), rtol=0, atol=0)


@torch.inference_mode()
def test_zero_gains_recover_unboosted_control():
    control, _ = baseline.make("bytes", "control", 72)
    model, _ = factory.make("bytes", "both", 72)
    for layer in model.blocks:
        layer.memory.strength_gain.zero_()
        layer.memory.focus_gain.zero_()
    ids = torch.randint(256, (2, 33))
    torch.testing.assert_close(model.step(ids), control.step(ids), rtol=0, atol=0)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("sync", [False, True])
def test_gradients_and_optimizer(mode, sync):
    model = build(mode, sync)
    opt = train.optimizer(model, sync)
    decay = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    assert decay.keys() == {id(p) for p in model.parameters()}
    ids = torch.randint(10, (2, 49))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(ids, labels=ids.roll(1, 1))
    result.loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        if name.endswith("_gain"):
            assert p.grad.abs().sum() > 0 and decay[id(p)] == 0
            assert p.shape == (1 if mode == "shared" else 4, 1)
            if mode in ("strength", "focus"):
                assert name.endswith(mode + "_gain")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("sync", [False, True])
@torch.inference_mode()
def test_streaming(mode, sync):
    model = build(mode, sync).double().eval()
    for name, p in model.named_parameters():
        if name.endswith("_gain"):
            p.uniform_(0, 1 if "strength" in name else 2)
        if name.endswith("transition"):
            p.uniform_(0.001, 0.25)
        if name.endswith("signal"):
            p.normal_()
    ids = torch.randint(10, (2, 39))
    logits, cache = model.step(ids)
    head, state = model.step(ids[:, :17])
    tail, after = model.step(ids[:, 17:], state)
    torch.testing.assert_close((torch.cat((head, tail), 1), after), (logits, cache))
    state = None
    out = []
    for token in ids.unbind(1):
        scores, state = model.predict(token, state)
        out.append(scores)
    torch.testing.assert_close((torch.stack(out, 1), state), (logits, cache))


@torch.inference_mode()
def test_projection_and_per_head_update():
    model = build("both")
    m = model.blocks[0].memory
    m.strength_gain[:, 0] = torch.tensor([-1, 0.3, 1, 1.2])
    m.focus_gain[:, 0] = torch.tensor([2.1, 0.5, -1, 1.5])
    features = torch.randn(2, 16, 96)
    scores = torch.randn(2, 16, 4, 32)
    w = torch.rand(2, 16, 4, 1)
    amount = w + (1 - w) * torch.rand_like(w)
    keep, write, g = m.coefficients(scores, features, w, amount)
    model.project_gains()
    torch.testing.assert_close(m.strength_gain[:, 0], torch.tensor([0.0, 0.3, 1.0, 1.0]))
    torch.testing.assert_close(m.focus_gain[:, 0], torch.tensor([2.0, 0.5, 0.0, 1.5]))
    for h in range(4):
        base, advance = g[:, :, h], w[:, :, h]
        s = scores[:, :, h] * (1 + advance * m.focus_gain[h])
        active = s >= s.topk(m.config.topk).values[..., -1:]
        expected = s.masked_fill(~active, -torch.inf).softmax(-1)
        mass = (base + (1 - base) * advance * m.strength_gain[h]) * amount[:, :, h]
        torch.testing.assert_close(write[:, :, h], expected * mass)
    assert torch.equal(keep, 1 - write)
    assert write.min() >= 0 and write.max() <= 1


@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_guard(mode):
    m = build(mode, guard=True).blocks[0].memory
    m.gate.bias.fill_(-18)
    scores = torch.randn(3, 256, 4, 32) * 6
    features = torch.randn(3, 256, 96)
    w = torch.rand(3, 256, 4, 1)
    keep, write, _ = m.coefficients(scores, features, w, w)
    assert (keep.double() + write.double() <= 1).all()
    assert not ((keep == 1) & (write > 0)).any()
