import pytest
import torch
from .train import make


@pytest.mark.parametrize("variant", ["lag", "tied", "tied4", "tied4dyn"])
def test_previous_address_is_causal_and_crosses_chunks(variant):
    model, _ = make("dialogue", variant, 0)
    ref, _ = make("dialogue", "context", 0)
    for k, p in model.state_dict().items():
        if k == "key.weight":
            continue
        b = ref.state_dict()[k]
        if k == "query.weight":
            b = b[-len(p):]
        assert torch.equal(p, b)
    model = model.double()
    ids = torch.randint(0, 64, (2, 25))
    trace = []
    z, _ = model.step(ids, diag=trace)
    u, r = trace[0]
    assert not u[:, 0].any()
    if variant == "tied":
        w = u[:, 1:] / u[:, 1:].sum(-1, keepdim=True)
        torch.testing.assert_close(w, r[:, :-1])
    pieces, state = [], None
    for part in ids.split([1, 7, 5, 12], 1):
        y, state = model.step(part, state)
        pieces.append(y)
    torch.testing.assert_close(z, torch.cat(pieces, dim=1), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(z, model(ids).logits, atol=1e-10, rtol=1e-10)
    z.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("variant", ["token", "context", "top4", "dynamic", "both"])
def test_pilot_uses_standard_logkv_first_block(variant):
    model, _ = make("selective", variant, 0, pilot_residual=True)
    model = model.double()
    ids = torch.randint(0, 10, (2, 33))
    x = model.emb(ids)
    h = model.layers[0](x)
    recall, _ = model._memory(x if variant == "token" else h, None, None)
    block = model.layers[1]
    h = h + block.attention(block.attention_norm(block.causal_conv(h + recall)))
    expected = model.head(model.norm(h + block.ffn(block.ffn_norm(h))))
    torch.testing.assert_close(model(ids).logits, expected)
    out1, state = model.step(ids[:, :15])
    out2, _ = model.step(ids[:, 15:], state)
    torch.testing.assert_close(torch.cat((out1, out2), dim=1), expected, atol=1e-10, rtol=1e-10)
