"""Independent dense reference and streaming tests for the attention controls."""
import pytest
import torch

from models.ablate_logkv.local import trim
from models.logkv.attention import LogKV


def reference(source, mode, x):
    """Compute each query against only its own aligned block using dense softmax."""
    b, n, d = x.shape
    shape = (b, n, source.num_heads, source.head_dim)
    q, k, v = (projection(x).view(shape) for projection in (source.lq, source.lk, source.lv))
    if source.k_norm is not None:
        k = source.k_norm(k)
    if source.v_norm is not None:
        v = source.v_norm(v)
    values = []
    for i in range(n):
        start = i if mode == "self" else i - i % source.chunk_size
        stop = i + int(source.self_slot)
        if start == stop:
            values.append(torch.zeros_like(v[:, i]))
            continue
        scores = (q[:, i:i+1] * k[:, start:stop]).sum(-1) / source.head_dim**.5
        weights = scores.softmax(1)
        values.append((weights.unsqueeze(-1) * v[:, start:stop]).sum(1))
    out = torch.stack(values, dim=1).reshape(b, n, d)
    if source.lg is not None:
        out = out * source.lg(x).sigmoid()
    return source.lo(out)


@pytest.mark.parametrize("mode,self_slot", [("self", True), ("local", True), ("local", False)])
@pytest.mark.parametrize("norm,gate", [(False, True), (True, False)])
def test_reference_and_grads(mode, self_slot, norm, gate):
    torch.manual_seed(31)
    src = LogKV(12, 4, 3, gated_attention=gate, self_slot=self_slot, kv_norm=norm).double()
    new = trim(src, mode)
    params = dict(new.named_parameters())
    keep = {n:p for n,p in src.named_parameters()
            if mode == "local" or not n.startswith(("lq.", "lk.", "k_norm."))}
    assert list(keep) == list(params)
    assert all(keep[k] is p for k, p in params.items())
    x = torch.randn(2, 23, 12, dtype=torch.double, requires_grad=True)
    expected = reference(src, mode, x)
    actual = new(x)
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
    coeff = torch.randn_like(actual)
    inputs = (x, *params.values())
    truth = torch.autograd.grad(expected, inputs, coeff)
    grads = torch.autograd.grad(actual, inputs, coeff)
    torch.testing.assert_close(grads, truth, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("mode", ["self", "local"])
def test_boundaries_and_state(mode):
    torch.manual_seed(7)
    src = LogKV(12, 4, 3, gated_attention=True, self_slot=True).double().eval()
    src.recompute_attention = False
    new = trim(src, mode)
    assert not new.training
    x = torch.randn(2, 47, 12, dtype=torch.double, requires_grad=True)
    full = new(x)
    # Resetting the unmodified module every C raw tokens prevents compressed
    # summaries from ever contributing. The self-only control resets every token.
    width = src.chunk_size if mode == "local" else 1
    expected = torch.cat([src(tokens) for tokens in x.split(width, 1)], 1)
    torch.testing.assert_close(full, expected, atol=1e-11, rtol=1e-11)
    total, state, results = 0, None, []
    for part in x.split([1, 6, 1, 28, 11], 1):
        saved = state.clone() if state is not None else None
        if part.size(1) == 1:
            logits, end = new.predict(part[:, 0], state)
            logits = logits[:, None]
        else:
            logits, end = new.step(part, state)
        torch.testing.assert_close(state, saved)
        total += part.size(1)
        tail = total % width
        if tail:
            assert end.shape == (2, tail, 12)
            assert end.untyped_storage().nbytes() == end.numel() * end.element_size()
        else:
            assert end is None
        results.append(logits)
        state = end
    chunked = torch.cat(results, 1)
    torch.testing.assert_close(chunked, full, atol=1e-11, rtol=1e-11)
    inputs = (x, *new.parameters())
    coeff = torch.randn_like(full)
    torch.testing.assert_close(torch.autograd.grad(chunked, inputs, coeff),
                               torch.autograd.grad(full, inputs, coeff), atol=1e-11, rtol=1e-11)


def test_guard_unsupported_variants():
    with pytest.raises(ValueError, match="phase"):
        trim(LogKV(8, 4, phase_emb=True), "local")
    with pytest.raises(ValueError, match="self slot"):
        trim(LogKV(8, 4, self_slot=False), "self")
    with pytest.raises(ValueError, match="Expected"):
        trim(LogKV(8, 4), "unexpected")
