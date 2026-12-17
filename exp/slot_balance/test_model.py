"""CPU checks of the slot-addressing and training variants."""

import math
import random

import pytest
import torch
from torch.nn import functional as F

from exp.soft_logkv.train import make as make_soft
from exp.streaming.tasks import batch
from models.slot_balance.modeling import routing_loss
from .train import make


@pytest.fixture
def dialogue():
    # Include all initialization turns and the subsequent GET responses.
    return batch("dialogue", 193, 2, random.Random(372))


def test_base_matches_original_tied4(dialogue):
    model, _ = make("base", 0)
    reference, _ = make_soft("dialogue", "tied4", 0)
    ids, labels = dialogue
    before = reference.double()(ids, labels=labels)
    after = model.double()(ids, labels=labels)
    torch.testing.assert_close(after.logits, before.logits, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(after.loss, before.loss)
    before.loss.backward()
    after.loss.backward()
    old = dict(reference.named_parameters())
    assert old.keys() == dict(model.named_parameters()).keys()
    for name, p in model.named_parameters():
        assert torch.equal(p, old[name])
        torch.testing.assert_close(p.grad, old[name].grad, msg=name)


@pytest.mark.parametrize("variant", ["orth", "mi-orth", "cut-orth", "all"])
def test_orthogonal_initialization_only_changes_slot_keys(variant):
    model, _ = make(variant, 1)
    original, _ = make("base", 1)
    params = dict(original.named_parameters())
    for name, p in model.named_parameters():
        if name != "addr":
            assert torch.equal(p, params[name]), name
    keys = model.addr.detach().double()
    torch.testing.assert_close(keys @ keys.T / keys.size(-1), torch.eye(len(keys), dtype=keys.dtype),
                               atol=2e-6, rtol=0)
    assert model.addr.requires_grad


@pytest.mark.parametrize("floor", [0, 2, 4])
def test_routing_loss_is_per_sequence_with_detached_gate(floor):
    # Sequence 1 has a concentrated marginal. Sequence 2 exercises the entropy cap.
    scores = torch.tensor([
        [[3, 2, 1, 0], [7, 0, 0, 0], [0, 3, 2, 1], [6, 0, 0, 0]],
        [[0, 0, 0, 4], [6, 0, 0, 0], [0, 5, 0, 0], [0, 0, 4, 0]],
    ], dtype=torch.double, requires_grad=True)
    gate = torch.tensor([[0, .6, .1, .8], [0, .2, .2, .2]],
                        dtype=scores.dtype).unsqueeze(-1).requires_grad_()
    expected = []
    for logits, mass in zip(scores, gate.detach()):
        weights = mass[:, 0] / mass.sum()
        distribution = torch.distributions.Categorical(logits=logits)
        conditional = weights @ distribution.entropy()
        marginal = torch.distributions.Categorical(probs=weights @ distribution.probs).entropy()
        expected.append(conditional - (marginal.clamp_max(math.log(floor)) if floor else marginal))
    ref = torch.stack(expected).mean()
    actual = routing_loss(scores, gate, floor=floor)
    torch.testing.assert_close(actual, ref)
    actual.backward()
    assert gate.grad is None and not scores.grad[:, 0].any()
    torch.testing.assert_close(scores.grad, torch.autograd.grad(ref, scores)[0])


def test_routing_loss_zero_mass_or_extreme_scores():
    scores = torch.tensor([[[1000., -1000.], [-1000., 1000.]]], requires_grad=True)
    zeros = scores.new_zeros(1, 2, 1)
    inactive = routing_loss(scores, zeros)
    balanced = routing_loss(scores, 1 - zeros)
    torch.testing.assert_close(inactive, scores.new_zeros(()))
    torch.testing.assert_close(balanced, scores.new_tensor(-math.log(2)))
    (inactive + balanced).backward()
    assert scores.grad.isfinite().all()


@torch.inference_mode()
def test_threshold_renormalizes_top4_and_preserves_gate(dialogue):
    ids, _ = dialogue
    traces = []
    for variant in ("base", "cut"):
        model, _ = make(variant, 0)
        # Force both broad and sharp writes so some of the top four are removed.
        model.query.weight.mul_(4)
        model.double().step(ids, diag=traces)
    (base, base_read), (cut, read) = traces
    torch.testing.assert_close(base_read, read)
    assert not base[:, 0].any() and not cut[:, 0].any()
    gate = base[:, 1:].sum(-1, keepdim=True)
    assert (gate > 0).all()
    torch.testing.assert_close(cut[:, 1:].sum(-1, keepdim=True), gate)
    # The previous read distribution identifies the same address as this write.
    scores, indices = read[:, :-1].topk(4, dim=-1)
    prob = scores / scores.sum(-1, keepdim=True)
    clipped = (prob - .1).clamp_min(0)
    assert (clipped == 0).any() and ((clipped > 0).sum(-1) > 1).any()
    expected = torch.zeros_like(base[:, 1:]).scatter(
        -1, indices, clipped / clipped.sum(-1, keepdim=True))
    torch.testing.assert_close(cut[:, 1:], gate * expected, atol=1e-11, rtol=1e-11)
    assert torch.equal(cut[:, 1:].eq(0), expected.eq(0))


@pytest.mark.parametrize("variant", [
    "base", "mi", "cut", "orth", "mi-cut", "mi-orth", "cut-orth", "all", "floor", "floor-all", "mild",
])
def test_loss_gradients_streaming_and_causality(variant, dialogue):
    model, _ = make(variant, 0)
    model.double()
    ids, labels = dialogue
    result = model(ids, labels=labels)
    assert torch.isfinite(result.loss)
    ce = F.cross_entropy(result.logits.float().flatten(0, 1), labels.flatten())
    torch.testing.assert_close(result.ce, ce)
    if model.config.coefficient:
        # Dense reads at t-1 define the write distribution before top-k at t.
        # Effective writes sum to the scalar gate, even with thresholding.
        with torch.no_grad():
            diag = []
            model.step(ids, diag=diag)
            (write, read), = diag
            ref = routing_loss(read[:, :-1].log(), write[:, 1:].sum(-1, keepdim=True),
                               floor=model.config.floor, sharp_weight=model.config.sharp_weight)
        torch.testing.assert_close(result.aux, ref, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(result.loss, ce + model.config.coefficient * ref)
    else:
        assert result.aux is None
        torch.testing.assert_close(result.loss, ce)
    result.loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.addr.grad.norm() > 0
    model.eval()
    with torch.inference_mode():
        other = ids.clone()
        other[0, 137:] = 0
        other[1] = 6
        torch.testing.assert_close(model(other).logits[0, :137], result.logits[0, :137],
                                   atol=1e-10, rtol=1e-10)
        state, pieces = None, []
        for part in ids.split([1, 7, 24, 96, 1, 64], 1):
            if part.shape[1] == 1:
                z, state = model.predict(part[:, 0], state)
                z = z[:, None]
            else:
                z, state = model.step(part, state)
            pieces.append(z)
        torch.testing.assert_close(torch.cat(pieces, 1), result.logits,
                                   atol=1e-10, rtol=1e-10)


def test_weakening_conditional_entropy_keeps_marginal_weight():
    scores = torch.tensor([[[4., 2., 1.], [1., 2., 3.]]], dtype=torch.float64)
    gate = torch.ones(1, 2, 1, dtype=scores.dtype)
    conditional = torch.distributions.Categorical(logits=scores).entropy().mean()
    actual = routing_loss(scores, gate, sharp_weight=.25)
    torch.testing.assert_close(actual, routing_loss(scores, gate) - .75*conditional)
    assert make("mild", 0)[0].config.sharp_weight == .25
