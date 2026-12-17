"""CPU comparisons with the common clock, including untied per-head controls."""
import pytest
import torch

from exp.multihead_assoc import factory as shared
from exp.independent_assoc import factory
from models.independent_assoc import IndependentAssoc
from models.phase_logkv import configuration
from models.sync_logkv.modeling import _scan


def _untied(heads, sync):
    torch.manual_seed(94)
    config = configuration("margin" if sync else "contextual", 10)
    model = IndependentAssoc(config, heads, sync=sync).double().eval()
    with torch.no_grad():
        model.phase_actions.weight.normal_(0, .04)
        model.phase_actions.bias.view(heads, 3)[:, 0].copy_(torch.linspace(.5, 1.5, heads))
        model.phase_mix.uniform_(1., 6.)
        if sync:
            model.transition.uniform_(.05, .8)
            model.signal.normal_(0, .1)
    return model


@pytest.mark.parametrize("mode", ["h2", "h4"])
@pytest.mark.parametrize("sync", [False, True])
def test_initial_forward_and_gradient_match_when_clocks_are_tied(mode, sync):
    heads = int(mode[1:])
    independent, initial = factory.make("selective", mode, 2)
    baseline, ref_initial = shared.make("selective", mode, 2)
    assert initial == ref_initial
    if sync:
        independent = factory.to_sync(mode, independent.state_dict())
        baseline = shared.to_sync(mode, baseline.state_dict())
        assert independent.transition.shape == (heads, 2, 2)
        assert independent.signal.shape == (heads, 4, 96)
    assert independent.phase_actions.weight.shape == (3 * heads, 96)
    assert independent.phase_mix.shape == (heads, 1)
    independent.double()
    baseline.double()
    # When the clocks coincide, each formerly shared gradient equals the
    # sum of the gradients of the copies. All other parameters are paired.
    params = dict(independent.named_parameters())
    assert set(params) == set(dict(baseline.named_parameters()))
    for name, orig in baseline.named_parameters():
        copies = params[name].view(-1, *orig.shape)
        torch.testing.assert_close(copies, orig.expand_as(copies), rtol=0, atol=0)
    x = torch.randint(10, (3, 53))
    y = x.roll(-1, 1)
    new = independent(x, y)
    ref = baseline(x, y)
    for a, b in zip(new, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
    new.loss.backward()
    ref.loss.backward()
    for name, orig in baseline.named_parameters():
        grad = params[name].grad
        assert grad is not None and grad.isfinite().all(), name
        total = grad.reshape(-1, *orig.shape).sum(0)
        torch.testing.assert_close(total, orig.grad, rtol=1e-7, atol=1e-9, msg=name)


@pytest.mark.parametrize("change", ["action", "mix", "transition"])
@torch.no_grad()
def test_perturbing_one_head_leaves_others_unchanged(change):
    model = _untied(4, True)
    x = torch.randn(3, 27, 96, dtype=torch.double)
    ctx = torch.randn_like(x)

    def trace():
        diag = []
        model._memory(x, None, diag, ctx)
        writes, reads = diag[0]
        return model.velocities(model.pre(x)), writes, reads

    before = trace()
    if change == "action":
        model.phase_actions.bias.view(4, 3)[1, 0] += 2.
    elif change == "mix":
        model.phase_mix[1] -= 4.
    else:
        model.transition[1].zero_()
    after = trace()
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a[:, :, [0, 2, 3]], b[:, :, [0, 2, 3]], rtol=0, atol=0)
    velocity, writes, reads = [not torch.allclose(a[:, :, 1], b[:, :, 1])
                               for a, b in zip(before, after, strict=True)]
    assert velocity == (change == "action")
    assert writes == (change != "transition")
    assert reads


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("heads", [2, 4])
@torch.inference_mode()
def test_causal_chunks_one_token_and_rollover(heads, sync):
    model = _untied(heads, sync)
    x = torch.randint(10, (3, 83))
    ref = model(x).logits
    torch.testing.assert_close(ref[:, :38], model(x[:, :38]).logits)
    pieces, state = [], None
    for block in x.split([1, 3, 23, 1, 39, 16], 1):
        logits, state = model.step(block, state)
        pieces.append(logits)
    torch.testing.assert_close(ref, torch.cat(pieces, dim=1))
    slots, query, _ = state[1]
    assert slots.shape == (3, 1, heads, 32, 32 // heads)
    assert query.numel() == 3 * 32
    # Cross the wrap with single-token rather than multi-token calls.
    logits, state = model.step(x[:, :37])
    torch.testing.assert_close(ref[:, :37], logits)
    for index in range(37, 83):
        logits, state = model.predict(x[:, index], state)
        torch.testing.assert_close(ref[:, index], logits)


@torch.inference_mode()
def test_per_head_sync_and_mean_action_signal():
    model = _untied(4, True)
    z = torch.randn(3, 67, 96, dtype=torch.double)
    velocities, write, read, _, signal = model._positions(z, None)
    signals = []
    for h in range(model.heads):
        v = velocities[:, :, h]
        w, r, _, _, prev = _scan(v, model.transition[h], model.config.slots, None)
        torch.testing.assert_close(w, write[:, :, h])
        torch.testing.assert_close(r, read[:, :, h])
        pairs = (prev.unsqueeze(-1) * v.unsqueeze(-2)).flatten(-2)
        signals.append(pairs @ model.signal[h])
    torch.testing.assert_close(signal, torch.stack(signals).mean(0))


def test_travel_excess_computed_before_averaging_across_heads():
    model = _untied(2, False)
    scores = torch.randn(3, 48, 2, 32, dtype=torch.double)
    strength = torch.rand(3, 48, 2, 1, dtype=torch.double)
    still = torch.zeros(3, 48, 2, 2, dtype=torch.double)
    moving = still.clone()
    moving[:, :, 1, 0] = 1.
    # One head moves 48 times and the other never moves. Pooling their
    # velocities before thresholding would wrongly eliminate the penalty.
    penalty = model._auxiliary(scores, strength, moving) - model._auxiliary(scores, strength, still)
    assert penalty.item() == pytest.approx(model.config.budget * (48 - 32) / (2 * 48))


def test_independent_clock_gradients_under_bfloat16_autocast():
    model = _untied(4, True).float().train()
    x = torch.randint(10, (3, 48))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(x, x.roll(-1, 1))
    result.loss.backward()
    for p in (model.phase_actions.weight, model.phase_mix, model.transition, model.signal):
        assert p.grad is not None and p.grad.isfinite().all()
        assert p.grad.reshape(model.heads, -1).abs().sum(1).gt(0).all()
