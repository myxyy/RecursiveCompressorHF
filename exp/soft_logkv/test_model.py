"""CPU checks of the gated slot recurrence and its integration into LogKV."""
import pytest
import torch
from torch.nn import functional as F

from models.soft_logkv import SoftConfig, SoftLogKV
from models.soft_logkv.modeling import prefix


@pytest.mark.parametrize("length", [1, 2, 3, 31, 64, 129])
def test_parallel_scan_matches_serial_values_and_gradients(length):
    rng = torch.Generator().manual_seed(134)
    a = torch.rand(2, length, 5, 1, dtype=torch.double, generator=rng)
    a[:, :, 0] = 1.0
    a[:, ::4, 1] = 0.0
    a.requires_grad_()
    b = torch.randn(2, length, 5, 3, dtype=torch.double, generator=rng, requires_grad=True)
    states = [b[:, 0]]
    for i in range(1, length):
        states.append(a[:, i] * states[-1] + b[:, i])
    expected = torch.stack(states, 1)
    actual = prefix(a, b)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    cotangent = torch.randn(b.shape, dtype=b.dtype, generator=rng)
    args = (a, b) if length > 1 else (b,)
    torch.testing.assert_close(torch.autograd.grad(actual, args, cotangent),
                               torch.autograd.grad(expected, args, cotangent),
                               atol=1e-12, rtol=1e-12)


def _model(placement, topk, dynamic):
    torch.manual_seed(342)
    cfg = SoftConfig(vocab_size=10, placement=placement, topk=topk, dynamic=dynamic)
    return SoftLogKV(cfg).double()


@pytest.fixture
def ids():
    x = torch.randint(1, 9, (2, 67), generator=torch.Generator().manual_seed(27))
    x[0, 4:41] = 0
    x[:, -11:] = 9
    return x


@pytest.mark.parametrize("placement", ["first", "token", "context"])
@pytest.mark.parametrize("topk", [0, 4])
@pytest.mark.parametrize("dynamic", [False, True])
@torch.inference_mode()
def test_causal_streaming_and_routing(placement, topk, dynamic, ids):
    model = _model(placement, topk, dynamic).eval()
    expected = model(ids).logits
    changed = ids.clone()
    changed[0, 31:] = (changed[0, 31:] + 1) % 10
    changed[1] = 0
    torch.testing.assert_close(model(changed).logits[0, :31], expected[0, :31],
                               rtol=1e-10, atol=1e-10)
    diag = []
    actual, _ = model.step(ids, diag=diag)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    (write, read), = diag
    assert write.shape == read.shape == (*ids.shape, 32)
    assert (write >= 0).all() and (read > 0).all()
    assert (write.sum(-1) < 1).all()
    assert (write.count_nonzero(dim=-1) == (topk or 32)).all()
    torch.testing.assert_close(read.sum(-1), torch.ones_like(read[..., 0]))
    state, parts = None, []
    for chunk in ids.split([1, 7, 8, 1, 46, 1, 3], dim=1):
        if chunk.size(1) == 1:
            logits, state = model.predict(chunk[:, 0], state)
            logits = logits[:, None]
        else:
            logits, state = model.step(chunk, state)
        parts.append(logits)
    torch.testing.assert_close(torch.cat(parts, 1), expected, rtol=1e-10, atol=1e-10)


@torch.inference_mode()
def test_repeated_symbol_routing_depends_on_context_or_dynamic_keys(ids):
    def routes(placement, dynamic):
        diag = []
        _model(placement, 0, dynamic).eval().step(ids, diag=diag)
        return tuple(x[:, -10:] for x in diag[0])

    raw_write, raw_read = routes("token", False)
    for r in (raw_write, raw_read):
        torch.testing.assert_close(r, r[:, :1].expand_as(r))
    context_write, context_read = routes("context", False)
    dynamic_write, dynamic_read = routes("token", True)
    # With static write keys and a token-only input, dynamic keys affect only reads.
    torch.testing.assert_close(dynamic_write, dynamic_write[:, :1].expand_as(dynamic_write))
    for r in (context_write, context_read, dynamic_read):
        assert (r[:, 1:] - r[:, :-1]).abs().max() > 1e-9


@pytest.mark.parametrize("topk,dynamic", [(0, False), (4, True)])
@torch.inference_mode()
def test_memory_matches_serial_read_then_write(topk, dynamic):
    torch.manual_seed(91)
    cfg = SoftConfig(vocab_size=10, topk=topk, dynamic=dynamic, slots=7, dk=5, dv=3)
    model = SoftLogKV(cfg).double().eval()
    x = torch.randn(2, 19, cfg.d_model, dtype=torch.double)
    initial = torch.randn(2, 1, cfg.slots, cfg.dv + dynamic * cfg.dk, dtype=x.dtype)
    actual, final = model._memory(x, initial, None)
    state = initial[:, 0]
    outputs = []
    for z in model.pre(x).unbind(1):
        write, read = model.query(z).chunk(2, dim=-1)
        keys = model.addr + (state[..., cfg.dv:] if dynamic else 0)
        scores = (read[:, None] * keys).sum(-1) / cfg.dk**0.5
        values = state[..., :cfg.dv]
        outputs.append(model.out((scores.softmax(-1)[..., None] * values).sum(1)))

        weights = write @ model.addr.T / cfg.dk**0.5
        if topk:
            cutoff = weights.sort(descending=True).values[:, topk-1:topk]
            weights = weights.masked_fill(weights < cutoff, -torch.inf)
        u = model.gate(z).sigmoid() * weights.softmax(dim=-1)
        payload = model.val(z)
        if dynamic:
            payload = torch.cat((payload, model.key(z)), dim=-1)
        state = torch.lerp(state, payload[:, None], u[..., None])
    torch.testing.assert_close(actual, torch.stack(outputs, dim=1), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(final[:, 0], state, atol=1e-12, rtol=1e-12)
    assert final.untyped_storage().nbytes() == initial.numel() * initial.element_size()
    if topk:
        diag = []
        _, one_step = model._memory(x[:, :1], initial, diag)
        untouched = diag[0][0] == 0
        assert untouched.any() and torch.equal(one_step[untouched], initial[untouched])


@pytest.mark.parametrize("placement,topk,dynamic", [("first", 0, False), ("context", 4, True)])
def test_masked_loss_and_chunked_gradients(placement, topk, dynamic, ids):
    model = _model(placement, topk, dynamic)
    labels = (ids + 1) % 10
    labels[:, :43] = -100
    output = model(ids, labels=labels)
    loss = F.cross_entropy(output.logits.flatten(0, 1), labels.flatten())
    torch.testing.assert_close(output.loss.double(), loss, atol=1e-6, rtol=1e-6)
    loss.backward()
    reference = {}
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        reference[name] = param.grad.clone()
    model.zero_grad(set_to_none=True)
    state, outputs = None, []
    for chunk in ids.split([9, 34, 24], dim=1):
        logits, state = model.step(chunk, state)
        outputs.append(logits)
    F.cross_entropy(torch.cat(outputs, dim=1).flatten(0, 1), labels.flatten()).backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference[name], atol=1e-10, rtol=1e-8, msg=name)
