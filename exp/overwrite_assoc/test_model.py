"""Control initialization, scan semantics, causal decoding and update constraints."""

import pytest
import torch

from models.overwrite_assoc import (
    MODES,
    OverwriteAssoc,
    guard_coefficients,
    sparse_actions,
)
from models.phase_logkv import configuration

from . import factory


def build(mode, sync=False, guard=False):
    torch.manual_seed(81)
    cfg = configuration("margin" if sync else "contextual", 10)
    return OverwriteAssoc(cfg, depth=2, mode=mode, sync=sync, guard=guard)


@pytest.mark.parametrize("task", factory.VOCAB)
def test_common_initial_values_and_original_logits(task):
    ref, expected = factory.previous.make(task, "d4", 1)
    ids = torch.randint(ref.config.vocab_size, (3, 36))
    for mode in MODES:
        m, digest = factory.make(task, mode, 1)
        state = m.state_dict()
        assert all(torch.equal(v, state[k]) for k, v in ref.state_dict().items())
        if mode == "base":
            assert digest == expected
            torch.testing.assert_close(m.step(ids), ref.step(ids), rtol=0, atol=0)
        if task == "selective":
            synced = factory.to_sync(mode, state)
            assert all(torch.equal(v, synced.state_dict()[k]) for k, v in state.items())


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("sync", (False, True))
@torch.inference_mode()
def test_chunking_and_causality(mode, sync):
    m = build(mode, sync).double().eval()
    ids = torch.randint(10, (2, 47))
    if sync:
        for b in m.blocks:
            b.memory.signal.normal_()
            b.memory.transition.uniform_(0.001, 0.25)
    # Full pass, uneven chunks, and streaming one token at a time.
    logits, cache = m.step(ids)
    head, history = m.step(ids[:, :25])
    before = history[0][0].clone()
    tail, state = m.step(ids[:, 25:], history)
    assert torch.equal(before, history[0][0])
    torch.testing.assert_close((torch.cat((head, tail), 1), state), (logits, cache))
    last, pieces = None, []
    for tok in ids.unbind(1):
        y, last = m.predict(tok, last)
        pieces.append(y)
    torch.testing.assert_close((torch.stack(pieces, 1), last), (logits, cache))


@pytest.mark.parametrize("mode", MODES)
def test_gate_gradient_and_update_domain(mode):
    m = build(mode, True).train()
    ids = torch.randint(10, (3, 41))
    seen = []

    def capture(k, w, v, updated):
        assert ((k >= 0) & (w >= 0) & ((k + w) <= 1 + 2e-7)).all()
        assert ((k == 1) & (w == 0)).sum(-1).min() >= 28
        state = torch.zeros_like(updated[:, 0])
        for t in range(ids.size(1)):
            state = k[:, t, ..., None] * state + w[:, t, ..., None] * v[:, t, :, None]
            torch.testing.assert_close(state, updated[:, t], atol=1e-6, rtol=1e-5)
        seen.append(True)

    for block in m.blocks:
        block.memory.monitor = capture
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = m(ids, labels=ids.roll(-1, 1))
    result.loss.backward()
    assert len(seen) == 2
    for key, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), key
        if "extra" in key or "sharpness" in key:
            assert p.grad.abs().sum() > 0


def test_sparse_exact_operations_and_unaddressed_slot():
    z = torch.tensor([[[[-50.0], [50.0], [-50.0]]]])
    e = torch.tensor([[[[-50.0], [-50.0], [50.0]]]])
    k, w = sparse_actions(torch.tensor([1.0, 0.0]), z, e)
    assert k.flatten().tolist() == [1, 1, 0, 1, 0, 1]
    assert w.flatten().tolist() == [0, 0, 1, 0, 0, 0]


@pytest.mark.parametrize("mode", MODES)
def test_fp32_simplex_after_rounding(mode):
    m = build(mode, guard=True).blocks[0].memory
    m.gate.bias.data.fill_(-18)
    scores = torch.randn(3, 512, 4, 32) * 7
    features = torch.randn(3, 512, 96)
    advance = torch.rand(3, 512, 4, 1)
    k, w, _ = m.coefficients(scores, features, advance, advance)
    assert ((k.double() + w.double()) <= 1).all()
    assert not ((k == 1) & (w > 0)).any()
    a = torch.cat([torch.rand(1024), torch.tensor([2.0**-25, 1.0, 0.0])])
    b = 1 - a
    k, w = guard_coefficients(b, a)
    assert (k.double() + w.double() <= 1).all()
    assert w[-3] == 0


@pytest.mark.parametrize("mode", ("erase", "sparse"))
def test_erase_is_independent_of_value_injection(mode):
    m = build(mode).blocks[0].memory.double()
    scores = torch.zeros(1, 1, 4, 32, dtype=torch.float64)
    scores[..., 3] = 100.0
    features = torch.zeros(1, 1, 96, dtype=torch.float64)
    a = torch.ones(1, 1, 4, 1, dtype=torch.float64)
    with torch.no_grad():
        m.gate.bias.fill_(-100.0)
        m.extra.bias.fill_(100.0)
    k, w, _ = m.coefficients(scores, features, a, a)
    assert (k[..., 3] == 0).all() and w.abs().max() < 1e-35
    k, w, _ = m.coefficients(scores, features, a * 0, a * 0)
    assert (k == 1).all() and (w == 0).all()


def test_movement_strength_and_sharpness():
    m = build("motion").blocks[0].memory.double()
    scores = torch.randn(1, 3, 4, 32, dtype=torch.float64)
    features = torch.randn(1, 3, 96, dtype=torch.float64)
    a = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)[None, :, None, None]
    k, w, g = m.coefficients(scores, features, a, torch.ones_like(a))
    top, ix = ((1 + a) * scores).topk(4)
    dist = torch.zeros_like(scores).scatter(-1, ix, top.softmax(-1))
    torch.testing.assert_close(w, dist * (g + (1 - g) * a))
    torch.testing.assert_close(k, 1 - w)


def test_regularizer_on_original_segments(monkeypatch):
    m = build("erase", True).train()
    seen = []

    def capture(scores, gate, velocity):
        seen.append((scores.shape, gate.shape, velocity.shape))
        return scores.mean()

    for b in m.blocks:
        b.memory.aux_rows = 32
        monkeypatch.setattr(b.memory, "_auxiliary", capture)
    ids = torch.randint(10, (8, 4 * 19))
    m(ids, labels=ids.roll(1, 1))
    assert seen == [((32, 19, 4, 32), (32, 19, 4, 1), (32, 19, 4, 2))] * 2
