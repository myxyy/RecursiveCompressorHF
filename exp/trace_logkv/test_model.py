"""CPU checks for the causal traces and their integration into LogKV."""
from io import BytesIO
import random

import pytest
import torch
from torch.nn import functional as F

from models.trace_logkv import TraceConfig, TraceLogKV
from models.trace_logkv.traces import ordered, successors


VOCAB = 11


def _inputs():
    ids = torch.randint(VOCAB, (3, 73), generator=torch.Generator().manual_seed(27))
    ids[0, 2:51] = 6  # Entire chunks may be inactive in just one batch row.
    ids[1, :12] = torch.tensor([0, 8, 8, 0, 1, 9, 1, 8, 0, 8, 8, 0])
    ids[2, -17:] = 10
    return ids


def _reference(ids, active, window, slots, depth):
    """Insert a transition when its successor arrives. Read order before insertion."""
    events = torch.full((*ids.shape, window), VOCAB)
    edges = torch.full((*ids.shape, depth), VOCAB)
    for b, row in enumerate(ids.tolist()):
        history = []
        table = [[] for _ in range(slots)]
        for t, token in enumerate(row):
            if t:
                table[row[t - 1] % slots].append(token)
            matches = table[token % slots]
            for i, item in enumerate(reversed(matches[-depth:])):
                edges[b, t, i] = item
            for i, item in enumerate(reversed(history[-window:])):
                events[b, t, i] = item
            if active[token]:
                history.append(token)
    return events, edges


@pytest.mark.parametrize("window,slots,depth", [(5, 8, 4), (1, 1, 1), (12, 16, 9)])
@pytest.mark.parametrize("mask", ["all", "some", "none"])
def test_traces_vs_causal_reference(window, slots, depth, mask):
    ids = _inputs()
    active = torch.ones(VOCAB, dtype=torch.bool)
    if mask == "some":
        active[[3, 6, 10]] = False
    elif mask == "none":
        active.zero_()
    events, edges = _reference(ids, active, window, slots, depth)
    rng = random.Random(135)
    random_cuts = sorted(rng.sample(range(1, ids.size(1)), k=13))
    for cuts in ([], random_cuts, range(1, ids.size(1))):
        seq_state = key_state = None
        start = 0
        for end in [*cuts, ids.size(1)]:
            segment = ids[:, start:end]
            seq, seq_state = ordered(segment, active, window, seq_state)
            key, key_state = successors(segment, VOCAB, slots, depth, key_state)
            torch.testing.assert_close(seq, events[:, start:end])
            torch.testing.assert_close(key, edges[:, start:end])
            start = end


@pytest.fixture
def model():
    torch.manual_seed(312)
    config = TraceConfig(vocab_size=VOCAB, d_model=32, num_heads=2, window=5, depth=4, slots=8)
    model = TraceLogKV(config).double()
    counts = torch.ones(VOCAB, dtype=torch.long)
    counts[6] = 40
    model.fit_clock(counts)
    return model


def test_only_a_strict_majority_stops_the_clock(model):
    assert torch.equal(model.reader.active, torch.arange(VOCAB) != 6)
    counts = torch.ones(VOCAB, dtype=torch.long)
    counts[4] = VOCAB - 1
    model.fit_clock(counts)
    assert model.reader.active.all()
    counts[4] += 1
    model.fit_clock(counts)
    assert torch.equal(model.reader.active, torch.arange(VOCAB) != 4)


@torch.inference_mode()
def test_reader_matches_chronological_gated_overwrite(model):
    ids = _inputs()
    reader, cfg = model.reader, model.config
    events, edges = _reference(ids, reader.active, cfg.window, cfg.slots, cfg.depth)
    table = model.embedding.weight
    lag_weights = reader.lags(table).softmax(-1)[ids]
    event_values = F.pad(reader.ordered_value(table), (0, 0, 0, 1))
    ordered_mean = (lag_weights[..., None] * event_values[events]).sum(-2)
    gate = F.pad(reader.write(table).sigmoid(), (0, 0, 0, 1))
    values = F.pad(reader.successor_value(table), (0, 0, 0, 1))
    memory = torch.zeros_like(ordered_mean)
    for symbol in edges.flip(-1).unbind(-1):
        memory = torch.lerp(memory, values[symbol], gate[symbol])
    actual, _ = reader(ids, table)
    torch.testing.assert_close(actual, ordered_mean + memory, rtol=1e-12, atol=1e-12)


def _stream(model, ids, cuts, *, decode=False):
    state = None
    pieces = []
    start = 0
    for end in cuts:
        if decode and end == start + 1:
            logits, state = model.predict(ids[:, start], state)
            logits = logits[:, None]
        else:
            logits, state = model.step(ids[:, start:end], state)
        pieces.append(logits)
        start = end
    assert start == ids.size(1)
    return torch.cat(pieces, dim=1)


@torch.inference_mode()
def test_forward_step_and_predict(model):
    model.eval()
    ids = _inputs()
    expected = model(ids).logits
    assert expected.shape == (*ids.shape, VOCAB)
    assert torch.isfinite(expected).all()
    cuts = [1, 3, 4, 15, 17, 49, 55, 63, 64, 65, ids.size(1)]
    for ends, decode in [(cuts, False), (cuts, True), (range(1, ids.size(1) + 1), True)]:
        actual = _stream(model, ids, ends, decode=decode)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@torch.inference_mode()
def test_future_and_other_rows_do_not_affect_prefix(model):
    model.eval()
    ids = _inputs()
    expected = model(ids).logits
    modified = ids.clone()
    modified[0, 31:] = (modified[0, 31:] + 1) % VOCAB
    modified[1:] = 6
    actual = model(modified).logits
    torch.testing.assert_close(actual[0, :31], expected[0, :31], atol=1e-10, rtol=1e-10)


def test_masked_loss_and_chunked_gradients(model):
    model.train()
    ids = _inputs()
    labels = (ids + 1) % VOCAB
    labels[:, :42] = -100  # Prefix parameters must receive gradients across chunk boundaries.
    output = model(ids, labels=labels)
    expected = F.cross_entropy(output.logits.flatten(0, 1), labels.flatten())
    torch.testing.assert_close(output.loss.double(), expected, rtol=1e-6, atol=1e-6)
    expected.backward()
    reference = {}
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        reference[name] = param.grad.clone()
    model.zero_grad(set_to_none=True)
    logits = _stream(model, ids, [7, 16, 42, 64, ids.size(1)])
    F.cross_entropy(logits.flatten(0, 1), labels.flatten()).backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference[name], atol=1e-10, rtol=1e-8, msg=name)


def test_empty_supervision(model):
    ids = _inputs()[:, :12]
    loss = model(ids, labels=torch.full_like(ids, -100)).loss
    assert loss.item() == 0
    loss.backward()
    assert all(not torch.count_nonzero(p.grad) for p in model.parameters())


@torch.inference_mode()
def test_checkpoint_restores_fitted_clock_and_weights(model):
    model.eval()
    ids = _inputs()
    checkpoint = BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    expected = model(ids).logits
    model.fit_clock(torch.ones(VOCAB, dtype=torch.long))
    assert not torch.equal(model(ids).logits, expected)
    restored = TraceLogKV(model.config).double().eval()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(restored(ids).logits, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_vocabulary_permutation_preserves_logits():
    """With no hash collisions even the suppressed ID can be freely renamed."""
    torch.manual_seed(91)
    cfg = TraceConfig(vocab_size=VOCAB, slots=16, d_model=32, num_heads=2)
    original, renamed = TraceLogKV(cfg).double(), TraceLogKV(cfg).double()
    counts = torch.arange(VOCAB)
    counts[7] = 100
    original.fit_clock(counts)
    perm = torch.arange(VOCAB).roll(5)
    renamed.load_state_dict(original.state_dict())
    renamed.fit_clock(counts[perm.argsort()])
    renamed.embedding.weight[perm] = original.embedding.weight
    renamed.head.weight[perm] = original.head.weight
    ids = _inputs()
    torch.testing.assert_close(renamed(perm[ids]).logits[..., perm], original(ids).logits,
                               atol=1e-10, rtol=1e-10)


def test_large_alphabet_bag_values_and_gradients():
    model = TraceLogKV(TraceConfig(vocab_size=512, d_model=16)).double()
    table = model.embedding.weight
    indices = torch.tensor([[[0, 1, 1], [511, 512, 348]]])
    weights = torch.randn(1, 2, 3, dtype=torch.double, requires_grad=True)
    actual = model.reader.mix(indices, weights, table)
    expected = (weights[..., None] * F.pad(table, (0, 0, 0, 1))[indices]).sum(-2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), (weights, table)),
                               torch.autograd.grad(expected.sum(), (weights, table)))


def test_trace_storage_is_bounded_across_long_chunks():
    x = torch.randint(64, (2, 8192))
    _, (cache, pending) = successors(x, 64, 64, 32)
    _, recent = ordered(x, torch.ones(64, dtype=torch.bool), 16)
    assert cache.shape == (2, 64, 32) and pending.shape == (2, 1) and recent.shape == (2, 16)
    for t in (cache, pending, recent):
        assert t.untyped_storage().nbytes() == t.element_size() * t.numel()
