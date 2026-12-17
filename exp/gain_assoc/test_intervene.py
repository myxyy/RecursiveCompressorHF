"""CPU tests for gain-only edits, pairing and per-setting archive integrity."""

import pytest
import torch

from exp.sync_logkv.stress import Stress
from models.gain_assoc import GainAssoc

from . import factory, intervene


@torch.no_grad()
def varied(task, mode):
    model = factory._model(task, mode, sync=task == "selective")
    for layer, block in enumerate(model.blocks):
        for name, scale in (("strength", 1.0), ("focus", 2.0)):
            gain = getattr(block.memory, name + "_gain")
            if isinstance(gain, torch.nn.Parameter):
                values = torch.arange(gain.numel()).reshape_as(gain) + 4 * layer
                gain.copy_((values if name == "strength" else 16 - values) * scale / 16)
    return model


@pytest.mark.parametrize(
    "mode,setting", [(m, s) for m in factory.MODES for s in intervene.settings(m)]
)
def test_gain_only_edits(mode, setting):
    model = varied("selective", mode)
    before = factory.gains(model)
    other = {k: v.clone() for k, v in model.state_dict().items() if not k.endswith("_gain")}
    intervene.apply(model, setting)
    for name, values in factory.gains(model).items():
        original = torch.tensor(before[name])
        if setting == "fixed":
            expected = torch.ones_like(original)
        elif setting == "mean":
            expected = original.mean(dim=1, keepdim=True).expand_as(original)
        else:
            expected = original[:, [3, 0, 1, 2]]
        assert torch.equal(torch.tensor(values), expected)
    current = model.state_dict()
    for key, value in other.items():
        assert torch.equal(current[key], value), key


def test_invalid_settings():
    assert intervene.settings("both") == ("fixed", "mean", "roll")
    with pytest.raises(ValueError):
        intervene.apply(varied("dialogue", "both"), "bad")
    for mode in ("shared", "focus", "strength"):
        assert intervene.settings(mode) == ("fixed",)
        with pytest.raises(ValueError):
            intervene.apply(varied("pcfg", mode), "roll")


@torch.inference_mode()
def test_fixed_recovers_the_initial_unit_gain_function():
    model, _ = factory.make("pcfg", "both", 37)
    tokens = torch.randint(64, (2, 19))
    original = model(tokens).logits
    for block in model.blocks:
        block.memory.strength_gain.zero_()
        block.memory.focus_gain.zero_()
    assert not torch.allclose(original, model(tokens).logits)
    intervene.apply(model, "fixed")
    assert torch.equal(original, model(tokens).logits)


def checkpoint(root, task, mode, stage):
    path = factory.path(root, task, mode, 0, stage)
    path.parent.mkdir(parents=True)
    meta = {"task": task, "mode": mode, "stage": stage, "seed": 0}
    model = varied(task, mode)
    torch.save({"meta": meta, "model": model.state_dict()}, path)
    return path, factory.gains(model)


def test_copy_intervention_is_reproducible_and_recounted(tmp_path, monkeypatch):
    source, gains = checkpoint(tmp_path, "selective", "both", "reuse")
    source_hash = intervene.digest(source)
    monkeypatch.setattr(GainAssoc, "cuda", lambda self: self)

    def predictable(self, ids, state=None):
        start = state or 0
        end = start + ids.size(1)
        pred = torch.arange(start, end).expand_as(ids) % 10
        return torch.nn.functional.one_hot(pred, 10).float(), end

    monkeypatch.setattr(GainAssoc, "step", predictable)
    case = Stress(2026, 17, 10, 43, [(10, 0, 0)] * 17)
    monkeypatch.setitem(intervene.copy_eval.CASES, "many", case)
    folder = tmp_path / "eval" / "selective-both-0" / "reuse"
    x, y, pos, chunk = intervene.copy_eval._examples("many", case)
    assert x.size(1) > chunk == 997
    for setting in intervene.SETTINGS:
        args = (tmp_path, "selective", "both", 0, setting)
        row = intervene.run(*args)
        assert row["weights_sha256"] == source_hash == intervene.digest(source)
        assert row["before"] == gains and row["setting"] == setting
        assert row == intervene.read(folder / f"{setting}.json") == intervene.run(*args)
        saved = torch.load(folder / f"{setting}.pt", weights_only=True)["many"]
        assert torch.equal(saved, (pos % 10).expand_as(y))
    assert not (folder / "result.json").exists() and not (folder / "answers.pt").exists()
    row["copy"]["many"]["request_exact"] += 1
    with pytest.raises(ValueError, match="Invalid many"):
        intervene.verify_copy(folder, row)
    (folder / "roll.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="archive changed"):
        intervene.run(*args)
    meta = intervene.read(folder / "roll.json")
    meta["before"]["strength"][0][0] = -1.0
    intervene.store(folder / "roll.json", meta)
    with pytest.raises(ValueError, match="Conflicting checkpoint"):
        intervene.run(*args)


@pytest.mark.parametrize("task", ["pcfg", "dialogue", "bytes"])
def test_noncopy_uses_same_score_protocol(tmp_path, monkeypatch, task):
    _, original = checkpoint(tmp_path, task, "both", "phase")
    monkeypatch.setattr(GainAssoc, "cuda", lambda self: self)

    def measure(model, folder, task_name, generation):
        assert folder.name == "phase" and task_name == task and not generation
        assert factory.gains(model) != original
        return {"data": {"validation": 1}, "bytes" if task == "bytes" else "gold": {}}

    monkeypatch.setattr(intervene.evaluate, "_measure", measure)
    row = intervene.run(tmp_path, task, "both", 0, "mean")
    folder = tmp_path / "eval" / f"{task}-both-0" / "phase"
    assert row == intervene.read(folder / "mean.json")
    assert row["before"] == original and row["data"] == {"validation": 1}
