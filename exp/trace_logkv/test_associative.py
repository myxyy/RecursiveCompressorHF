"""CPU checks for TraceLogKV with only the successor memory enabled."""

from dataclasses import replace
from io import BytesIO

import pytest
import torch
from torch.nn import functional as F

from exp.trace_logkv.evaluate import load
from models.trace_logkv import TraceConfig, TraceLogKV, modeling


@pytest.fixture
def ids():
    x = torch.randint(11, (2, 69), generator=torch.Generator().manual_seed(302))
    x[0, :8] = torch.tensor([0, 8, 0, 0, 8, 1, 9, 1])  # hash collisions and repeats
    x[1, 5:46] = 7
    return x


@pytest.fixture
def model():
    torch.manual_seed(97)
    cfg = TraceConfig(vocab_size=11, d_model=32, num_heads=2, window=0, slots=8, depth=4)
    return TraceLogKV(cfg).double()


def test_negative_window_is_invalid():
    with pytest.raises(ValueError):
        TraceConfig(vocab_size=11, window=-1)


@torch.inference_mode()
def test_no_ordered_parameters_storage_or_calls(model, ids, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("ordered memory was invoked with window=0")

    monkeypatch.setattr(modeling, "ordered", forbidden)
    assert all(getattr(model.reader, name, None) is None for name in ("active", "lags", "ordered_value"))
    assert set(model.reader.state_dict()) == {"write.weight", "write.bias", "successor_value.weight"}
    with pytest.raises(ValueError, match="disabled"):
        model.fit_clock(torch.bincount(ids.flatten(), minlength=model.config.vocab_size))
    model(ids)
    _, state = model.step(ids[:, :-1])
    _, next_state = model.predict(ids[:, -1], state)
    for (recent, (cache, pending)), _ in (state, next_state):
        assert recent is None
        assert cache.shape == (len(ids), model.config.slots, model.config.depth)
        assert pending.shape == (len(ids), 1)


@torch.inference_mode()
def test_associative_causality_and_streaming(model, ids):
    model.eval()
    expected = model(ids).logits
    changed = ids.clone()
    changed[:, 31:] = (changed[:, 31:] + 1) % model.config.vocab_size
    torch.testing.assert_close(model(changed).logits[:, :31], expected[:, :31], atol=1e-10, rtol=1e-10)
    state = None
    pieces = []
    for token in ids.T:
        scores, state = model.predict(token, state)
        pieces.append(scores)
    torch.testing.assert_close(torch.stack(pieces, 1), expected, atol=1e-10, rtol=1e-10)
    a, state = model.step(ids[:, :15])
    b, state = model.predict(ids[:, 15], state)
    c, _ = model.step(ids[:, 16:], state)
    torch.testing.assert_close(torch.cat((a, b[:, None], c), 1), expected, atol=1e-10, rtol=1e-10)


def test_matches_full_model_without_ordered_contribution(model, ids):
    full = TraceLogKV(replace(model.config, window=5)).double()
    full.fit_clock(torch.bincount(torch.tensor([7, 7, 7, 1]), minlength=11))
    with torch.no_grad():
        full.reader.ordered_value.weight.zero_()
    shared = full.state_dict()
    model.load_state_dict({k: shared[k] for k in model.state_dict()})
    labels = (ids + 1) % model.config.vocab_size
    labels[:, :47] = -100
    reference = full(ids, labels=labels)
    reference.loss.backward()
    first, state = model.step(ids[:, :47])
    rest, _ = model.step(ids[:, 47:], state)
    logits = torch.cat((first, rest), 1)
    torch.testing.assert_close(logits, reference.logits, atol=1e-10, rtol=1e-10)
    F.cross_entropy(logits.float().flatten(0, 1), labels.flatten()).backward()
    params = dict(full.named_parameters())
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        torch.testing.assert_close(p.grad, params[name].grad, atol=1e-10, rtol=1e-8, msg=name)
    assert model.reader.write.weight.grad.norm() > 0
    assert model.reader.successor_value.weight.grad.norm() > 0


@pytest.mark.parametrize("window", [0, 16])
@torch.inference_mode()
def test_checkpoint_config_compatibility(ids, window):
    # Serialize exactly the fields in checkpoints predating successor-only runs.
    config = dict(vocab_size=11, d_model=32, num_heads=2, num_layers=2, chunk_size=4,
                  conv_kernel_size=4, window=window, slots=64, depth=32)
    original = TraceLogKV(TraceConfig(**config)).eval()
    if window:
        original.fit_clock(torch.bincount(torch.tensor([7, 7, 7, 1]), minlength=11))
    stream = BytesIO()
    torch.save(dict(meta=dict(config=config), model=original.state_dict()), stream)
    stream.seek(0)
    restored, meta = load(stream)
    assert meta["config"] == config and restored.config == original.config
    torch.testing.assert_close(restored(ids).logits, original(ids).logits, atol=0, rtol=0)


def test_matched_training_initialization():
    from exp.trace_logkv.train import initialize
    cfg = TraceConfig(vocab_size=64, d_model=32)
    torch.manual_seed(0)
    reference = TraceLogKV(cfg)
    torch.manual_seed(0)
    full, full_hash = initialize(cfg)
    torch.manual_seed(0)
    ablated, ablated_hash = initialize(replace(cfg, window=0))
    assert full_hash == ablated_hash
    for name, p in ablated.named_parameters():
        assert torch.equal(reference.state_dict()[name], p)
        assert torch.equal(full.state_dict()[name], p)


def test_joint4_includes_original_streams_and_pcfg():
    from exp.trace_logkv.train import batches, schedule_for
    from exp.streaming import tasks
    import random

    assert schedule_for("joint") == ("copying", "selective-copying", "dialogue")
    assert schedule_for("joint4") == (*schedule_for("joint"), "pcfg")
    rng, lengths = random.Random(10002), random.Random(20002)
    stream = batches("pcfg", 2)
    for _ in range(3):
        length = lengths.choice((256, 512, 1024, 2048))
        x, y = next(stream)
        torch.testing.assert_close((x, y), tasks.batch("pcfg", length, 16, rng))
        assert torch.equal(x[:, 1:], y[:, :-1]) and (y != -100).all()
