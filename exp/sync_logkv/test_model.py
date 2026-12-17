"""CPU checks of the synchronized scan and its PhaseLogKV integration."""

import pytest
import torch

from models.phase_logkv import PhaseLogKV, configuration
from models.sync_logkv import SyncLogKV, advance


def serial(v, transition, slots, state):
    """Reference using two absolute cursors, without a difference scan."""
    w, gap, prev = state
    r = w + gap
    written, read, gated = [], [], []
    for speed in v.split(1, dim=1):
        action = torch.cat((speed, 1 - speed.sum(-1, keepdim=True)), dim=-1)
        gate = torch.einsum("bti,ij,btj->bt", prev, transition, action).unsqueeze(-1).clamp(0, 1)
        read.append(r)
        r = (1 - gate) * r + gate * w + speed[..., 1:]
        w = w + speed[..., :1]
        written.append(w)
        gated.append(gate)
        prev = action
    return (torch.cat(written, 1), torch.cat(read, 1), torch.cat(gated, 1),
            (w % slots, r - w, prev))


@pytest.mark.parametrize("length", [1, 18, 91])
def test_advance_values_and_gradients(length):
    torch.manual_seed(length)
    v = torch.randn(2, length, 3, dtype=torch.double).softmax(-1)[..., :2]
    transition = torch.tensor([[.4, .3, .9], [-.3, .6, 1.8], [.1, .5, .7]], dtype=v.dtype)
    state = (v.new_tensor([[[6.8]], [[.1]]]), v.new_tensor([[[-10.]], [[15.]]]),
             v.new_tensor([[[1., 0., 0.]], [[0., .2, .8]]]))
    inputs = (v, transition, *state)
    for x in inputs:
        x.requires_grad_()
    expected = serial(v, transition, 7, state)
    actual = advance(v, transition, 7, state)
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)

    def flat(output):
        return (*output[:3], *output[3])

    directions = tuple(torch.randn_like(y) for y in flat(expected))
    reference = torch.autograd.grad(flat(expected), inputs, directions)
    scan = torch.autograd.grad(flat(actual), inputs, directions)
    torch.testing.assert_close(scan, reference, atol=1e-11, rtol=1e-11)


def test_partial_sync_across_wrap_and_chunks():
    # After 17 writes W wraps to 1, but the signed gap is still -17.
    v = torch.tensor([[[1., 0.]] * 17 + [[0., 1.], [0., 0.], [1., 0.]]])
    gate = torch.zeros(3, 3)
    gate[0, 1] = .5
    gate[1, 2] = 1.
    w, r, g, state = advance(v, gate, 8)
    assert g[0, -3:, 0].tolist() == [.5, 1., 0.]
    assert r[0, -3:, 0].tolist() == [0., 9.5, 17.]
    carry = None
    chunks = []
    for part in v.split([17, 1, 2], dim=1):
        a, b, c, carry = advance(part, gate, 8, carry)
        chunks.append(torch.cat((a % 8, b % 8, c), dim=-1))
    torch.testing.assert_close(torch.cat(chunks, 1), torch.cat((w % 8, r % 8, g), dim=-1))
    torch.testing.assert_close(carry, state)
    for x in carry:
        assert x.untyped_storage().nbytes() == x.numel() * x.element_size()


@pytest.mark.parametrize("variant", ["contextual", "margin"])
@torch.inference_mode()
def test_zero_gate_matches_parent(variant):
    torch.manual_seed(14)
    config = configuration(variant, 10)
    old, new = PhaseLogKV(config).double(), SyncLogKV(config).double()
    assert new.load_state_dict(old.state_dict(), strict=False) == (["transition"], [])
    assert not new.transition.any()
    ids = torch.randint(10, (2, 87))
    torch.testing.assert_close(new(ids, labels=ids), old(ids, labels=ids), atol=1e-10, rtol=1e-10)
    before = after = None
    for part in ids.split([55, 1, 31], dim=1):
        ref_diag, diag = [], []
        expected, before = old.step(part, before, diag=ref_diag)
        actual, after = new.step(part, after, diag=diag)
        torch.testing.assert_close((actual, diag), (expected, ref_diag), atol=1e-10, rtol=1e-10)
        memory, prev, (w, gap, _) = after[1]
        phase = torch.cat((w, w + gap), -1) % config.slots
        torch.testing.assert_close((memory, prev, phase), before[1], atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("variant", ["contextual", "margin"])
def test_learning_from_zero_and_causal_streaming(variant):
    torch.manual_seed(18)
    model = SyncLogKV(configuration(variant, 10)).double()
    ids = torch.randint(10, (2, 73))
    labels = ids.roll(-1, 1)
    labels[:, ::3] = -100
    result = model(ids, labels=labels)
    result.loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    # A dead clamp at exactly zero would silently freeze the new parameters.
    assert model.transition.grad.norm() > 0
    model.eval()
    with torch.inference_mode():
        model.transition.uniform_(.1, .8)
        whole = model(ids).logits
        assert not torch.allclose(whole, result.logits)
        diag, other_diag = [], []
        output, state = model.step(ids, diag=diag)
        torch.testing.assert_close(whole, output, atol=1e-10, rtol=1e-10)
        other = ids.clone()
        other[:, 41:] = (other[:, 41:] + 1) % 10
        changed, _ = model.step(other, diag=other_diag)
        for a, b in zip((output, *diag[0]), (changed, *other_diag[0]), strict=True):
            torch.testing.assert_close(a[:, :41], b[:, :41], atol=1e-10, rtol=1e-10)
        for parts in (ids.split([1, 9, 42, 1, 20], 1), ids.split(1, 1)):
            pieces, current = [], None
            for part in parts:
                if part.size(1) == 1:
                    y, current = model.predict(part[:, 0], current)
                    y = y[:, None]
                else:
                    y, current = model.step(part, current)
                pieces.append(y)
            torch.testing.assert_close(torch.cat(pieces, 1), whole, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(current[1], state[1], atol=1e-10, rtol=1e-10)
