"""Cross-check local gain effects against a second, unit-gain coefficient call."""

from copy import deepcopy

import pytest
import torch

from . import factory, usage


@torch.inference_mode()
def test_local_deltas_on_matched_inputs():
    model, _ = factory.make("bytes", "both", 0)
    mem = model.blocks[0].memory
    fixed = deepcopy(mem)
    mem.strength_gain[:, 0] = torch.tensor([0.0, 0.5, 1.0, 0.25])
    mem.focus_gain[:, 0] = torch.tensor([0.0, 0.5, 1.0, 2.0])
    scores = torch.randn(2, 3, 4, mem.config.slots)
    features = torch.randn(2, 3, mem.config.d_model)
    advance = torch.rand(2, 3, 4, 1)
    amount = advance + (1 - advance) * 0.5
    mask = torch.tensor([[True, True, True], [True, False, False]])
    args = (scores, features, advance, amount)
    observations = []
    with usage._observe(mem, mask, observations):
        _, write, _ = mem.coefficients(*args)
    _, unit, _ = fixed.coefficients(*args)
    stats = observations[0]
    delta = (write.sum(-1) - unit.sum(-1))[mask]
    torch.testing.assert_close(stats["write_delta"], delta.double().sum(0), atol=1e-6, rtol=1e-6)
    share = write.amax(-1) / write.sum(-1) - unit.amax(-1) / unit.sum(-1)
    torch.testing.assert_close(
        stats["top1_share_delta"], share[mask].double().sum(0), atol=1e-6, rtol=1e-6
    )
    assert stats["write_delta"][0] < 0
    assert stats["top1_share_delta"][3] > 0
    assert stats["write_delta"][2] == stats["top1_share_delta"][2] == 0


@torch.inference_mode()
def test_masking_and_no_model_change():
    model, _ = factory.make("bytes", "both", 1)
    rows = torch.randint(256, (5, 15))
    rows[1, -4:] = usage.bytes_data.PAD
    before = model.step(rows.clamp_min(0))[0]
    stats = usage.measure(model, rows)
    assert torch.equal(before, model.step(rows.clamp_min(0))[0])
    assert stats["write"].shape == (4, 4)
    for key in ("write_delta", "top1_share_delta", "top1_mass_delta_focus"):
        assert not stats[key].any()
    # Appending ignored positions leaves the numerator and denominator invariant.
    padded = torch.nn.functional.pad(rows, (0, 8), value=usage.bytes_data.PAD)
    for name, value in usage.measure(model, padded).items():
        torch.testing.assert_close(value, stats[name], atol=1e-6, rtol=1e-6)


def test_zero_write_and_pooling():
    zero = torch.zeros(2)
    stats = {"write": zero, "top1_mass": zero, "top1_mass_delta_focus": zero}
    assert usage._summary(stats)["weighted_top1_share_delta"] is None
    stats.update(write=torch.tensor([0.1, 0.9]), top1_mass=torch.tensor([0.1, 0.45]))
    assert usage._summary(stats)["weighted_top1_share"] == pytest.approx(0.55)
    with pytest.raises(ValueError):
        usage.measure(None, torch.full((2, 8), usage.bytes_data.PAD))
