import json

import pytest
import torch

from . import clocks, factory


def test_pairwise_rates_and_wrapping():
    # At first position all idle, then three different actions.
    v = torch.tensor([[[0., 0.]]*3, [[1., 0.], [0., 1.], [0., 0.]]])
    pos = torch.tensor([[0., 31., 63.], [1., 1., 1.]])
    result = clocks._metrics(v, pos, pos + 64, 32)
    assert result["mean_tv"] == result["argmax_disagreement"] == .5
    # Three pairs at each of two positions, two pairs apart by one slot.
    assert result["write_distance"] == result["read_distance"] == pytest.approx(1/3)
    assert result["mean_actions"] == [[.5, 0., .5], [0., .5, .5], [0., 0., 1.]]


def test_selective_phases_and_symbols():
    seed = factory.make("selective", "h2", 0)[0]
    model = factory.to_sync("h2", seed.state_dict())
    x = torch.arange(10)[None, :]
    data = x, torch.ones_like(x, dtype=torch.bool)
    identical = clocks.evaluate(model, "selective", data)
    assert all(identical[k] == pytest.approx(0., abs=1e-5) for k in clocks.METRICS)
    with torch.no_grad():
        model.phase_actions.weight.zero_()
        model.phase_actions.bias.copy_(torch.tensor([20., 0., 0., 0., 20., 0.]))
    different = clocks.evaluate(model, "selective", data)
    json.dumps(different, allow_nan=False)
    assert different["mean_tv"] == different["argmax_disagreement"] == 1
    assert different["write_distance"] == 5.5 and different["read_distance"] == 4.5
    assert different["velocities"] == [[[1., 0.], [0., 1.]]]*10
    for group in ("blank", "digits", "marker"):
        assert different["by_type"][group] == [[1., 0.], [0., 1.]]


def test_bytes_mask_excludes_unscored_positions():
    model = factory.make("bytes", "h4", 0)[0]
    with torch.no_grad():
        model.phase_actions.bias[:3].copy_(torch.tensor([0., 20., 0.]))
    data = torch.arange(8)[None, :], torch.arange(8)[None, :] < 4
    partial = clocks.evaluate(model, "bytes", data)
    short = clocks.evaluate(model, "bytes", tuple(t[:, :4] for t in data))
    assert partial == short
