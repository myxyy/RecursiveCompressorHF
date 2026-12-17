import json

import pytest
import torch
from torch import nn

from . import context


class Memory(nn.Module):
    heads = 2

    def velocities(self, z):
        # Head 0 moves according to the feature. Head 1 is always idle.
        pair = torch.cat((z, 1-z), -1)
        return torch.stack((pair, torch.zeros_like(pair)), -2)


class Toy(nn.Module):
    """Token identity below, previous context above. Both are perfectly causal."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor([[0.], [.25], [1.], [.75]]))
        self.blocks = nn.ModuleList([nn.Module(), nn.Module()])
        for block in self.blocks:
            block.memory = Memory()

    def step(self, ids, state=None):
        features = self.emb(ids)
        if state is None:
            state = torch.zeros_like(features[:, :1])
        prev = torch.cat([state, features[:, :-1]], 1)
        lower = self.blocks[0].memory.velocities(features)
        upper = self.blocks[1].memory.velocities(prev)
        return torch.stack((lower, upper), 2), features[:, -1:]


def _calibrate(model, chunk=2):
    x = torch.tensor([[0, 1, 2, 1, 0], [2, 1, 0, 1, 0]])
    return context.measure(model, "toy", (x, x == 1), chunk=chunk)


def test_motion_statistics_are_conditional_and_masked():
    model = Toy()
    summary, table = _calibrate(model)
    json.dumps(summary, allow_nan=False)
    assert model.training
    assert summary["tokens"] == 4 and summary["observed_ids"] == [1]
    lower, upper = summary["layers"]
    assert lower["mean_tv"] == lower["argmax_change"] == 0
    assert upper["mean_tv"] == upper["argmax_change"] == .25
    active, idle = upper["per_head"]
    assert active["mean_tv"] == active["argmax_change"] == .5
    assert idle["mean_actions"] == [0., 0., 1.] and idle["mean_tv"] == 0
    assert table.shape == (2, 4, 2, 2)
    assert table[:, 1, 0].tolist() == [[.25, .75], [.5, .5]]
    assert table[:, (0, 2, 3)].isnan().all()
    assert _calibrate(model, chunk=5)[0]["table_sha256"] == summary["table_sha256"]


def test_replacement_tracks_ids_across_steps_and_restores_on_exit():
    model = Toy().eval()
    _, table = _calibrate(model)
    ids = torch.tensor([[2, 1, 3, 0, 1]])
    original = model.step(ids)[0]
    with pytest.raises(RuntimeError, match="abort"):
        with context.freeze(model, table):
            first, state = model.step(ids[:, :4])
            last, _ = model.step(ids[:, 4:], state)
            frozen = torch.cat([first, last], 1)
            assert frozen[:, :, 0].equal(original[:, :, 0])
            assert frozen[ids != 1].equal(original[ids != 1])
            assert (frozen[:, (1, 4), 1, 0] == .5).all()
            raise RuntimeError("abort")
    assert not model.emb._forward_pre_hooks
    assert all("velocities" not in vars(b.memory) for b in model.blocks)
    assert model.step(ids)[0].equal(original)


def test_layers_are_explicit_and_shape_checked():
    model = Toy().eval()
    _, table = _calibrate(model)
    ids = torch.tensor([[0, 1]])
    original = model.step(ids)[0]
    table = table.clone()
    table[0, 1] = 0
    with context.freeze(model, table, layers=[0]):
        actual = model.step(ids)[0]
        assert not actual[0, 1, 0].any()
        assert actual[:, :, 1].equal(original[:, :, 1])
    with pytest.raises(ValueError), context.freeze(model, table[:-1]):
        pass
    with pytest.raises(ValueError), context.freeze(model, table, layers=[1, 1]):
        pass


@pytest.mark.parametrize("sync", [False, True])
@torch.inference_mode()
def test_stacked_memory_step_and_predict(sync):
    from . import factory
    model = factory.make("selective", "d4", 3)[0]
    if sync:
        model = factory.to_sync("d4", model.state_dict())
    model.eval()
    ids = torch.randint(10, (3, 77))
    summary, table = context.measure(model, "selective", (ids, ids >= 0), chunk=16)
    assert table.shape == (4, 10, 4, 2)
    assert summary["layers"][0]["mean_tv"] < 1e-6
    assert summary["layers"][-1]["mean_tv"] > 1e-6
    ref = model(ids).logits
    with context.freeze(model, table):
        frozen = model(ids).logits
        assert not torch.equal(ref, frozen)
        _, state = model.step(ids[:, :-1])
        last, _ = model.predict(ids[:, -1], state)
        torch.testing.assert_close(frozen[:, -1], last, atol=2e-4, rtol=2e-4)
    assert torch.equal(ref, model(ids).logits)
