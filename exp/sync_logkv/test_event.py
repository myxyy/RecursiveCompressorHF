"""CPU tests for the event clock and paused or truncated copying requests."""
from unittest.mock import Mock

import pytest
import torch

from models.phase_logkv import configuration
from models.sync_logkv import SyncLogKV, advance
from .stress import Stress, recount
from .task import make_series
from .train import add_pauses


def serial(v, transition, slots, state):
    """Reference with absolute read/write positions and fractional event history."""
    w, gap, last = state
    r = w + gap
    rows = []
    for speed in v.split(1, dim=1):
        gate = torch.einsum("bti,ij,btj->bt", last, transition, speed).unsqueeze(-1).clamp(0, 1)
        before = r
        r = (1 - gate) * r + gate * w + speed[..., 1:]
        w = w + speed[..., :1]
        last = last * (1 - speed.sum(-1, keepdim=True)) + speed
        rows.append(torch.cat((w, before, gate), dim=-1))
    return torch.cat(rows, 1), (w % slots, r - w, last)


def test_fractional_events_forward_chunked_and_backward():
    torch.manual_seed(55)
    v = torch.randn(2, 51, 3, dtype=torch.double).softmax(-1)[..., :2]
    transition = v.new_tensor([[.2, .9], [.7, .35]])
    state = (v.new_tensor([[[3.9]], [[.7]]]), v.new_tensor([[[7.]], [[-11.]]]),
             v.new_tensor([[[.1, .9]], [[.7, .3]]]))
    inputs = (v, transition, *state)
    for x in inputs:
        x.requires_grad_()

    ref, end = serial(v, transition, 4, state)
    w, r, g, final = advance(v, transition, 4, state)
    raw = torch.cat((w, r, g), dim=-1)
    torch.testing.assert_close((raw, final), (ref, end), atol=1e-11, rtol=1e-11)
    carry, pieces = state, []
    for part in v.split([1, 15, 8, 26, 1], 1):
        a, b, c, carry = advance(part, transition, 4, carry)
        pieces.append(torch.cat((a % 4, b % 4, c), -1))
    chunks = torch.cat(pieces, 1)
    torch.testing.assert_close((chunks, carry), (torch.cat((w % 4, r % 4, g), -1), final),
                               atol=1e-11, rtol=1e-11)
    directions = tuple(torch.randn_like(x) for x in (ref, *end))
    grads = torch.autograd.grad((ref, *end), inputs, directions)
    for output in ((raw, *final), (chunks, *carry)):
        actual = torch.autograd.grad(output, inputs, directions)
        torch.testing.assert_close(actual, grads, atol=1e-11, rtol=1e-11)


def test_idle_neither_synchronizes_nor_forgets_last_movement():
    transition = torch.tensor([[0., 0.], [1., 0.]])
    events = torch.tensor([[[1., 0.]] * 5 + [[0., 1.]] * 2])
    _, _, _, start = advance(events, transition, 4)
    w, r, gate, state = advance(events.new_zeros(1, 1025, 2), transition, 4, start)
    assert not gate.any() and (w == 1).all() and (r == -2).all()
    torch.testing.assert_close(state, start)
    assert state[2].untyped_storage().nbytes() == 2 * events.element_size()
    # A resumed read is not a new request. The following write synchronizes.
    _, reads, gates, _ = advance(events.new_tensor([[[0., 1.], [1., 0.], [0., 1.]]]),
                                 transition, 4, state)
    assert gates.flatten().tolist() == [0., 1., 0.]
    assert reads.flatten().tolist() == [-2., -1., 1.]


def test_skip_idle_learns_from_zero_and_streams():
    torch.manual_seed(41)
    model = SyncLogKV(configuration("margin", 10), skip_idle=True).double()
    assert model.transition.shape == (2, 2) and not model.transition.any()
    x = torch.randint(10, (2, 73))
    model(x, labels=x).loss.backward()
    assert model.transition.grad.isfinite().all() and model.transition.grad.norm() > 0
    with torch.inference_mode():
        model.eval()
        model.transition.uniform_(.1, .8)
        y = model(x).logits
        first, state = model.step(x[:, :53])
        middle, state = model.predict(x[:, 53], state)
        last, _ = model.step(x[:, 54:], state)
        torch.testing.assert_close(torch.cat((first, middle[:, None], last), 1), y,
                                   atol=1e-10, rtol=1e-10)


def test_pause_and_cancel_alignment_and_scoring():
    case = Stress(765, 4, 6, 17, [(2, 0, 5), (6, 4, 7), (1, 1, 3)])
    x, gold, indices = case.examples()
    start = column = 0
    for take, at, gap in case.turns:
        # First marker is never scored, including a pause before answer one.
        first = start + case.length + case.horizon - 1
        data = x[:, start:first]
        digits = data[data != 0].reshape(case.batch, case.length)
        assert torch.equal(digits[:, :take], gold[:, column:column+take])
        stop = first + take + gap + 1
        markers = x[:, first:stop]
        assert markers[0].tolist() == [9] * (1 + at) + [0] * gap + [9] * (take - at)
        positions = torch.where(markers[0] == 9)[0][1:] + first
        assert torch.equal(positions, indices[column:column+take])
        start, column = stop, column + take
    assert start == x.size(1) and column == gold.size(1) == len(indices)
    pred = gold.clone()
    pred[0, 2], pred[1, -1] = 0, 0
    assert recount(case, pred, gold) == dict(all_exact=2, n=4, by_turn=[4, 3, 3],
                                            correct=34, digits=36)


@pytest.mark.parametrize("turn", [(0, 0, 0), (6, 0, 0), (4, 5, 1), (4, 1, -1)])
def test_invalid_stress_case(turn):
    with pytest.raises(ValueError):
        Stress(7, 2, 5, 15, [turn]).examples()


def test_training_pauses_keep_labels_in_lockstep():
    lengths, horizons = [4, 5, 6], [1, 11, 13]
    series = make_series(lengths, horizons, 3, torch.Generator().manual_seed(18))
    rng = Mock()
    rng.random.side_effect = [.1, .9, .2]
    rng.randint.side_effect = [3, 12, 1, 1]
    paused = add_pauses(series, lengths, horizons, rng)
    # Pause after the first answer on turn 1 and before the last on turn 3.
    for before, after in zip(series, paused, strict=True):
        expected = torch.cat((before[:, :6], before.new_zeros(3, 12), before[:, 6:-1],
                              before.new_zeros(3, 1), before[:, -1:]), 1)
        assert torch.equal(after, expected)


def test_visible_event_readout_and_predict():
    torch.manual_seed(2026)
    cfg = configuration("margin", 10)
    model = SyncLogKV(cfg, skip_idle=True, visible=True).double()
    ids = torch.randint(10, (3, 41))
    assert model.signal.shape == (4, 96) and not model.signal.any()
    model(ids, labels=ids.roll(-1, 1)).loss.backward()
    assert model.signal.grad.norm() > 0 and model.transition.grad.norm() > 0
    with torch.inference_mode():
        model.transition.uniform_(0, 1)
        model.signal.normal_()
        inputs = model.emb(ids)
        context = inputs.sin()
        visible, state = model._memory(inputs, None, None, context)
        v = model.velocities(model.pre(inputs))
        prev = torch.zeros_like(v[:, 0])
        signals = []
        for action in v.unbind(1):
            signals.append(torch.einsum("bi,bj,ijd->bd", prev, action, model.signal.view(2, 2, -1)))
            prev = (1 - action.sum(-1, keepdim=True))*prev + action
        output = model(ids).logits
        pieces, hidden = [], None
        for token in ids.unbind(1):
            logits, hidden = model.predict(token, hidden)
            pieces.append(logits)
        torch.testing.assert_close(output, torch.stack(pieces, 1))
        model.signal.zero_()
        blind, other = model._memory(inputs, None, None, context)
        torch.testing.assert_close(visible-blind, torch.stack(signals, 1))
        torch.testing.assert_close(state, other)
