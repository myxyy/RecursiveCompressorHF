"""The ablations must preserve streaming and remove the requested paths."""
import pytest
import torch

from models.ablate_logkv import restrict
from models.phase_logkv import configuration
from models.sync_logkv import SyncLogKV
from .bench import bytes_cached


@pytest.mark.parametrize("mode", ("full", "local", "self", "point", "ffn",
                                   "bare", "first", "second", "norecall"))
def test_paths(mode):
    torch.manual_seed(4)
    model = SyncLogKV(configuration("margin", 10), skip_idle=True, visible=True)
    restrict(model, mode).double()
    ids = torch.randint(10, (3, 71))
    with torch.no_grad():
        model.transition.uniform_()
        model.signal.normal_()
    result = model(ids, labels=ids)
    result.loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    with torch.no_grad():
        state = None
        seq = []
        for chunk in ids.split([3, 2, 1, 20, 45], 1):
            logits, state = model.step(chunk, state)
            seq.append(logits)
        torch.testing.assert_close(torch.cat(seq, 1), result.logits)
        if mode in ("point", "ffn", "bare"):
            assert bytes_cached(state[0]) == 0
            assert bytes_cached(state) == 3*1060*8
        if mode in ("ffn", "bare"):
            assert not list(model.layers[0].attention.parameters())
            assert not list(model.layers[0].causal_conv.parameters())
        if mode == "bare":
            assert not list(model.layers.parameters())
        if mode == "norecall":
            assert not model.out.weight.any() and model.signal.any()
