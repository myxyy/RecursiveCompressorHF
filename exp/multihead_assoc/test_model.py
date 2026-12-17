"""Mechanism-level checks, independent of the large benchmark artifacts."""
import math

import pytest
import torch

from models.multihead_assoc import MultiHeadAssoc
from models.phase_logkv import PhaseLogKV, configuration
from models.sync_logkv import SyncLogKV
from models.slot_balance.modeling import routing_loss


def build(heads, sync=False):
    torch.manual_seed(7)
    cfg = configuration("margin" if sync else "contextual", 10)
    model = MultiHeadAssoc(cfg, heads, sync=sync).double()
    if sync:
        with torch.no_grad():
            model.transition.copy_(torch.tensor([[.25, .5], [.4, .75]]))
            model.signal.normal_(0, .01)
    return model


@pytest.mark.parametrize("sync", (False, True))
def test_one_head_matches_reference_output_loss_and_gradients(sync):
    model = build(1, sync)
    ref = (SyncLogKV(model.config, skip_idle=True, visible=True)
           if sync else PhaseLogKV(model.config)).double()
    ref.load_state_dict(model.state_dict(), strict=True)
    x = torch.randint(10, (3, 49))
    y = x.roll(-1, 1)
    a, b = model(x, y), ref(x, y)
    for q, r in zip(a, b, strict=True):
        torch.testing.assert_close(q, r, rtol=1e-9, atol=1e-10)
    a.loss.backward()
    b.loss.backward()
    for key, p in model.named_parameters():
        torch.testing.assert_close(p.grad, ref.get_parameter(key).grad, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("sync", [False, True])
def test_chunk_and_token_step_are_causal(heads, sync):
    model = build(heads, sync).eval()
    x = torch.randint(10, (2, 97))
    with torch.inference_mode():
        ref = model(x).logits
        state = None
        parts = []
        for chunk in x.split([3, 1, 39, 11, 43], 1):
            output, state = model.step(chunk, state)
            parts.append(output)
        torch.testing.assert_close(torch.cat(parts, 1), ref)
        torch.testing.assert_close(model(x[:, :75]).logits, ref[:, :75])
        state = None
        for i in range(15):
            output, state = model.predict(x[:, i], state)
            torch.testing.assert_close(output, ref[:, i])
        slots, q, _ = state[1]
        assert slots.shape == (2, 1, heads, 32, 32 // heads)
        assert slots.numel() == 2048 and q.numel() == 64


@pytest.mark.parametrize("heads", [2, 4])
def test_head_by_head_sequential_reference(heads):
    model = build(heads)
    z = torch.randn(3, 23, 96, dtype=torch.double)
    ctx = torch.randn_like(z)
    diag = []
    output, (slots, _, _) = model._memory(z, None, diag, ctx)
    u, read = diag[0]
    assert u.shape == read.shape == (3, 23, heads, 32)
    assert (u.count_nonzero(dim=-1) <= 4).all()
    assert (u >= 0).all() and (u.sum(-1) <= 1).all()
    torch.testing.assert_close(read.sum(-1), torch.ones_like(read[..., 0]))
    norm, f = model.pre(z), model.pre(ctx)
    v = model.velocities(norm)
    phase = v.cumsum(1)
    q, val, gate = model.query(f), model.val(norm), model.gate(f).sigmoid()
    results = []
    for h in range(heads):
        d = 32//heads
        sl = slice(d*h, d*(h+1))
        bank = f.new_zeros(3, 32, d)
        seq = []
        for i in range(z.size(1)):
            key = model.addr[:, sl].T
            old = q[:, i-1, sl] if i else torch.zeros_like(q[:, 0, sl])
            base = (old @ key)/math.sqrt(d)
            write = model.address(base, phase[:, i, :1], v[:, i, :1])
            top, idx = write.topk(4, -1)
            strength = gate[:, i, h:h+1]
            amount = v[:, i, :1]
            amount = amount + (1-amount)*(base.amax(-1, keepdim=True)-model.phase_mix).tanh().relu()
            update = torch.zeros_like(write).scatter(-1, idx, top.softmax(-1)) * (strength*amount)
            pos = phase[:, i-1, 1:] if i else torch.zeros_like(v[:, i, 1:])
            weights = model.address((q[:, i, sl] @ key)/math.sqrt(d), pos, v[:, i, 1:], read=True)
            weights = weights.softmax(-1)
            torch.testing.assert_close(update, u[:, i, h])
            torch.testing.assert_close(weights, read[:, i, h])
            seq.append((bank * weights[..., None]).sum(1))
            bank = torch.lerp(bank, val[:, i, None, sl], update[..., None])
        torch.testing.assert_close(bank, slots[:, 0, h])
        results.append(torch.stack(seq, 1))
    torch.testing.assert_close(model.out(torch.cat(results, -1)), output)


def test_auxiliary_is_mean_per_head():
    m = build(4)
    scores = torch.randn(2, 43, 4, 32)
    gates = torch.rand(2, 43, 4, 1)
    v = torch.rand(2, 43, 1, 2)
    expected = torch.stack([routing_loss(scores[:, 1:, h], gates[:, 1:, h], 0, .25)
                            for h in range(4)]).mean()
    expected += 10 * (v.sum((1, 3)) - 32).relu().mean()/43
    torch.testing.assert_close(m._auxiliary(scores, gates, v), expected)


def test_invalid_heads():
    for n in (0, 3, 64):
        with pytest.raises(ValueError):
            build(n)


def test_frozen_intervention_and_stale_value_count():
    from .intervene import change, errors
    model = build(2, True)
    before = model.phase_mix.item()
    change(model, "both")
    assert model.phase_mix.item() == pytest.approx(before + math.log(4))
    assert model.config.precision == 4.
    x = torch.zeros((1, 4, 63), dtype=torch.long)
    x[0, -1, 0] = 1
    y = torch.ones((1, 40), dtype=torch.long)
    y[0, 32] = 2
    pred = y.clone()
    pred[0, 32] = 1
    pred[0, 10] = 3
    row = errors(x.flatten(1), y, pred, 43)
    assert row["matches_previous_slot"] == 1
    assert row["wrong_before_wrap"] == 1
    assert row["wrong_if_starts"] == row["wrong_if_delayed"] == 1
