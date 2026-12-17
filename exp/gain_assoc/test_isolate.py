"""A single-family reset leaves the other gain family and all weights intact."""

import pytest
import torch

from . import factory, isolate


@pytest.mark.parametrize("mode", isolate.MODES)
@pytest.mark.parametrize("name", isolate.SETTINGS)
def test_isolated_reset(mode, name):
    m, _ = factory.make("bytes", mode, 3)
    with torch.no_grad():
        for k, v in m.named_parameters():
            if k.endswith("_gain"):
                v.uniform_(0.2, 0.8)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    isolate.reset(m, name)
    changed = [k for k, v in m.state_dict().items() if not torch.equal(before[k], v)]
    assert len(changed) == m.depth
    assert all(k.endswith(name + "_gain") and m.state_dict()[k].eq(1).all() for k in changed)
    with pytest.raises(ValueError):
        isolate.reset(m, "bad")
