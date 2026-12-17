"""Clock interventions preserve all other learned parameters."""
import pytest
import torch

from models.independent_assoc import IndependentAssoc
from models.phase_logkv import configuration
from .tie import tie


@pytest.mark.parametrize("sync", [False, True])
@torch.no_grad()
def test_tied_heads_follow_donor_clock_only(sync):
    torch.manual_seed(23)
    model = IndependentAssoc(configuration("margin" if sync else "contextual", 10), 4, sync=sync)
    model.phase_actions.weight.normal_(0, .08)
    model.phase_mix.uniform_()
    if sync:
        model.transition.uniform_()
        model.signal.normal_()
    z = torch.randn(2, 67, 96)
    ref = model._positions(z, None)
    before = {name:p.clone() for name, p in model.named_parameters()}
    tie(model, 2)
    after = model._positions(z, None)
    for a, b in zip(after[:3], ref[:3], strict=True):
        torch.testing.assert_close(a, b[:, :, 2:3].expand_as(a))
    for name, p in model.named_parameters():
        if name not in ("phase_actions.weight", "phase_actions.bias", "transition"):
            assert torch.equal(p, before[name])
    with pytest.raises(ValueError):
        tie(model, 4)
