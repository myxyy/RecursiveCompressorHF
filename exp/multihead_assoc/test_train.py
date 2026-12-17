"""CPU-only checks for paired training. No archived data or checkpoints needed."""
import math

import pytest
import torch

from . import factory, train


@pytest.mark.parametrize("task", ["selective", "dialogue", "pcfg", "bytes"])
def test_split_heads_keep_initialization(task):
    base, single_init, _ = train.single.make(task, "full", 0)
    for mode in ("h2", "h4"):
        model, initial = factory.make(task, mode, 0)
        assert initial == single_init
        for name, weight in base.state_dict().items():
            target = model.state_dict()[name]
            if name in ("gate.weight", "gate.bias"):
                weight = weight.expand_as(target)
            assert torch.equal(target, weight), name


def test_stages_use_paired_parameter_groups():
    model, _ = factory.make("selective", "h4", 1)
    phase = train.optimizer(model, False)
    assert len(phase.param_groups) == 1
    assert phase.param_groups[0]["weight_decay"] == .01
    assert phase.param_groups[0]["lr"] == .002
    assert train.rates(1, 1600, False) == [.002/80]
    assert train.rates(80, 1600, False) == [.002]
    assert train.rates(1600, 1600, False) == pytest.approx([.0002])

    sync = factory.to_sync("h4", model.state_dict())
    opt = train.optimizer(sync, True)
    groups = opt.param_groups
    assert [g["weight_decay"] for g in groups] == [0., .01, 0.]
    assert groups[0]["params"] == [sync.transition]
    assert groups[2]["params"] == [sync.signal]
    assert {id(p) for g in groups for p in g["params"]} == {id(p) for p in sync.parameters()}
    assert train.rates(1, 200, True) == [.05, .0003, .03]
    scale = .55 + .45 * math.cos(math.pi * 199 / 200)
    assert train.rates(200, 200, True) == pytest.approx([scale * lr for lr in (.05, .0003, .03)])


def test_sync_rejects_unpaired_tasks():
    with pytest.raises(ValueError):
        train.reference("dialogue", 1, "sync")


def test_historical_models_are_read_only(tmp_path):
    with pytest.raises(ValueError, match="read-only"):
        train.train(tmp_path, "dialogue", "h1", 0)
    assert not list(tmp_path.iterdir())
