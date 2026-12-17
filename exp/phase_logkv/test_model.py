"""CPU checks for phase addressing, causal inference and paired training."""
import math

import pytest
import torch
from torch.nn import functional as F

from models.slot_balance.modeling import _Aux, routing_loss
from .train import make


BUDGET = ("bound", "limit", "split", "warm", "leak", "push", "hybrid", "contextual")
CONTENT = ("direct", "quiet", "soft", "diffuse", "focused", "decouple", "union") + BUDGET
VARIANTS = ("context", "token", "sparse", "relaxed", "broad", "early") + CONTENT


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("task", ["selective", "dialogue"])
def test_shared_mild_initialization(variant, task):
    original, digest = make("mild", 3, task)
    model, actual = make(variant, 3, task)
    assert digest == actual
    params = dict(model.named_parameters())
    for name, p in original.named_parameters():
        assert torch.equal(p, params.pop(name)), name
    assert set(params) == {"phase_mix", "phase_actions.weight", "phase_actions.bias"}
    assert model.config.coefficient == original.config.coefficient
    assert model.config.sharp_weight == original.config.sharp_weight
    assert model.phase_mix.sigmoid().item() == pytest.approx(model.config.mix)
    assert model.config.content_loss == (variant in CONTENT)
    assert model.config.direct == (variant in CONTENT and variant != "decouple")
    assert model.config.compete == (variant in ("union", "bound", "hybrid", "contextual"))
    assert model.config.contextual == (variant == "contextual")
    assert model.config.independent == (variant in ("split", "warm"))
    assert model.config.budget == (10. if variant in BUDGET else 0.)
    bias = model.phase_actions.bias
    torch.testing.assert_close(bias, bias.new_tensor([model.config.write_bias, 0., model.config.idle_bias]))


def action_probabilities(logits, independent):
    if independent:
        idle = logits[..., 2:].sigmoid()
        direction = logits[..., :2].softmax(-1)
        return torch.cat(((1 - idle) * direction, idle), -1)
    return logits.softmax(-1)


def reference(model, source, initial):
    """Advance one symbol at a time, wrapping each position on every step."""
    cfg = model.config
    n = len(source)
    if initial is None:
        memory = source.new_zeros(n, cfg.slots, cfg.dv)
        pending = source.new_zeros(n, cfg.dk)
        phase = source.new_zeros(n, 2)
    else:
        memory, pending, phase = (x[:, 0] for x in initial)
    mix = model.phase_mix.sigmoid()

    def address(query, position):
        distance = (position - torch.arange(cfg.slots)).abs()
        shortest = torch.minimum(distance, cfg.slots - distance)
        penalty = (cfg.precision * shortest.square()).clamp_max(24)
        content = F.linear(query, model.addr) / math.sqrt(cfg.dk)
        if cfg.compete:
            return (content.exp() + (model.phase_mix - penalty).exp()).log()
        return (1 - mix) * content - mix * penalty

    outputs, updates, reads, scores = [], [], [], []
    travel = source.new_zeros(n)
    for x in source.unbind(1):
        z = model.pre(x)
        query = model.query(z)
        read = address(query, phase[:, 1:]).softmax(-1)
        reads.append(read)
        outputs.append(model.out(torch.bmm(read[:, None], memory).squeeze(1)))
        action = action_probabilities(model.phase_actions(z), cfg.independent)
        delta = F.normalize((action - cfg.cutoff).relu(), p=1, dim=-1)[:, :2]
        travel += delta.sum(-1)
        phase = (phase + delta) % cfg.slots
        logits = address(pending, phase[:, :1])
        scores.append(logits)
        selected = logits.argsort(descending=True)[:, :cfg.topk]
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter(1, selected, True)
        write = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        amount = delta[:, :1]
        if cfg.fallback:
            content = F.linear(pending, model.addr) / math.sqrt(cfg.dk)
            confidence = (content.max(-1, keepdim=True).values - model.phase_mix).tanh().clamp_min(0.)
            amount = 1 - (1 - amount) * (1 - confidence)
        u = write * model.gate(z).sigmoid() * amount
        updates.append(u)
        memory = memory + u[..., None] * (model.val(z)[:, None] - memory)
        pending = query
    state = memory[:, None], pending[:, None], phase[:, None]
    out, u, read, logits = (torch.stack(seq, 1) for seq in (outputs, updates, reads, scores))
    if cfg.content_loss:
        z = model.pre(source)
        logits = F.linear(model.query(z[:, :-1]), model.addr) / math.sqrt(cfg.dk)
        gate = model.gate(z[:, 1:]).sigmoid()
    else:
        gate = u.sum(-1, keepdim=True)
    aux = routing_loss(logits, gate, cfg.floor, cfg.sharp_weight)
    aux += cfg.budget * (travel - cfg.slots).relu().mean() / source.size(1)
    return out, state, (u, read), aux


@pytest.mark.parametrize("variant", ("context", "sparse", "relaxed") + CONTENT)
@pytest.mark.parametrize("resume", [False, True])
@torch.inference_mode()
def test_scan_matches_causal_recurrence(variant, resume):
    model, _ = make(variant, 8, "copying")
    model.double()
    cfg = model.config
    source = torch.randn(2, 37, cfg.d_model, dtype=torch.double)
    initial = None
    if resume:
        # Put both cursors close to wrapping, with different values per batch.
        initial = (source.new_empty(2, 1, cfg.slots, cfg.dv).normal_(),
                   source.new_empty(2, 1, cfg.dk).normal_(),
                   source.new_tensor([[[31.8, 31.1]], [[31.5, 31.9]]]))
    expected, final, weights, aux = reference(model, source, initial)
    diag = []
    actual, state = model._memory(source, initial, diag)
    torch.testing.assert_close((actual, state, diag[0]), (expected, final, weights),
                               rtol=1e-10, atol=1e-10)
    info = _Aux()
    model._memory(source, initial, info)
    torch.testing.assert_close(info.value, aux)
    if not resume:
        assert not actual[:, 0].any()
        assert (diag[0][0][:, 0].sum(-1) > 0).all()


@pytest.mark.parametrize("variant", ["token", "relaxed", "direct", "quiet", "decouple",
                                     "split", "warm", "leak"])
def test_idle_is_exact_and_straight_through_only_changes_gradients(variant):
    model, _ = make(variant, 0, "selective")
    model.double()
    with torch.no_grad():
        model.phase_actions.weight.zero_()
        model.phase_actions.bias.copy_(torch.tensor([-2., -2., 2.]))
        source = model.emb(torch.zeros(1, 513, dtype=torch.long))
        cfg = model.config
        initial = (source.new_empty(1, 1, cfg.slots, cfg.dv).normal_(),
                   source.new_empty(1, 1, cfg.dk).normal_(), source.new_tensor([[[2.3, 7.5]]]))
        diag = []
        _, state = model._memory(source, initial, diag)
        assert not diag[0][0].any()
        assert torch.equal(initial[0], state[0]) and torch.equal(initial[2], state[2])
    v = model.velocities(model.pre(source[:, :1]))
    assert not v.any()
    v.sum().backward()
    grad = model.phase_actions.bias.grad
    if variant in ("relaxed", "quiet", "warm", "leak"):
        p = action_probabilities(model.phase_actions.bias, model.config.independent)
        expected, = torch.autograd.grad(p[:2].sum(), model.phase_actions.bias)
        torch.testing.assert_close(grad, expected)
        assert grad.norm() > 0
    else:
        assert not grad.any()


@pytest.mark.parametrize("variant", CONTENT)
def test_content_loss_matches_mild_even_with_no_motion(variant):
    model, _ = make(variant, 5, "selective")
    mild, _ = make("mild", 5, "selective")
    model.double()
    mild.double()
    ids = torch.randint(10, (2, 29))  # Below the travel budget even without any idle steps.
    with torch.no_grad():
        info = _Aux()
        mild._memory(mild.emb(ids), None, info)
        if variant == "contextual":
            first = model.layers[0]
            x = model.emb(ids)
            h = x + first.attention(first.attention_norm(first.causal_conv(x)))
            h = h + first.ffn(first.ffn_norm(h))
            mild._memory(h, None, info)
        ordinary = model(ids, labels=ids)
        model.phase_actions.weight.zero_()
        model.phase_actions.bias.copy_(torch.tensor([-2., -2., 2.]))
        model.phase_mix.fill_(-3.)
    idle = model(ids, labels=ids)
    torch.testing.assert_close(ordinary.aux, info.value)
    torch.testing.assert_close(idle.aux, info.value)
    idle.aux.backward()
    assert model.addr.grad.norm() > 0 and model.query.weight.grad.norm() > 0
    for p in (model.phase_mix, *model.gate.parameters()):
        assert p.grad is None
    for p in model.phase_actions.parameters():
        assert p.grad is None or not p.grad.any()


@pytest.mark.parametrize("variant", BUDGET)
def test_budget_counts_both_directions_before_wrapping_per_sequence(variant):
    model, _ = make(variant, 7, "copying")
    model.double()
    cfg = model.config
    # Both directions stay below the limit individually. Only row 0 exceeds
    # the budget when the directions are added, despite the same token count.
    source = torch.ones(2, 57, cfg.d_model, dtype=torch.double)
    source[0].neg_()
    with torch.no_grad():
        model.phase_actions.bias.zero_()
        model.phase_actions.weight.zero_()
        model.phase_actions.weight[2, 0] = 1.5
    z = model.pre(source)
    p = action_probabilities(model.phase_actions(z), cfg.independent)
    motion = F.normalize((p - cfg.cutoff).relu(), p=1, dim=-1)[..., :2]
    travel = motion.sum(1)
    assert (travel < cfg.slots).all()
    assert travel[0].sum() > cfg.slots > travel[1].sum()
    scores = F.linear(model.query(z[:, :-1]), model.addr) / math.sqrt(cfg.dk)
    content = routing_loss(scores, model.gate(z[:, 1:]).sigmoid(), cfg.floor, cfg.sharp_weight)
    info = _Aux()
    model._memory(source, None, info)
    scale = cfg.budget / (source.size(0) * source.size(1))
    torch.testing.assert_close(info.value - content, scale * (travel[0].sum() - cfg.slots))
    # Straight-through variants have the same forward budget but a dense gradient.
    grad_source = p[..., :2] if variant in ("leak", "warm") else motion
    expected, = torch.autograd.grad(scale * grad_source[0].sum(), model.phase_actions.bias)
    actual, = torch.autograd.grad(info.value, model.phase_actions.bias)
    assert expected.norm() > 0
    torch.testing.assert_close(actual, expected)


@torch.inference_mode()
def test_direct_adds_recall_to_residual_while_decouple_only_changes_aux():
    ids = torch.arange(30).reshape(2, 15) % 10
    residuals, results = {}, {}
    for variant in ("token", "direct", "decouple"):
        model, _ = make(variant, 4, "copying")
        model.double()

        def capture(module, args):
            residuals[variant] = args[0]

        with model.layers[1].ffn_norm.register_forward_pre_hook(capture):
            results[variant] = model(ids, labels=ids)
    recall, _ = model._memory(model.emb(ids), None, None)
    assert recall.norm() > 0
    torch.testing.assert_close(residuals["direct"] - residuals["decouple"], recall)
    torch.testing.assert_close(results["decouple"].logits, results["token"].logits)
    torch.testing.assert_close(results["decouple"].aux, results["direct"].aux)
    assert not torch.allclose(results["token"].aux, results["decouple"].aux)


@pytest.mark.parametrize("variant", VARIANTS)
def test_training_gradients_and_causal_streaming(variant):
    model, _ = make(variant, 7, "dialogue")
    model.double()
    ids = torch.randint(model.config.vocab_size, (2, 79))
    labels = ids.roll(-1, 1)
    labels[:, ::3] = -100
    result = model(ids, labels=labels)
    ce = F.cross_entropy(result.logits.flatten(0, 1).float(), labels.flatten())
    torch.testing.assert_close(result.ce, ce)
    torch.testing.assert_close(result.loss, ce + model.config.coefficient * result.aux)
    result.loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    for p in (model.phase_actions.weight, model.phase_mix, model.gate.weight, model.addr):
        assert p.grad.norm() > 0
    model.eval()
    with torch.inference_mode():
        diag = []
        logits, (_, memory) = model.step(ids, diag=diag)
        torch.testing.assert_close(logits, result.logits, atol=1e-10, rtol=1e-10)
        other = ids.clone()
        other[0, 43:] = 3
        other[1] = 5
        altered = []
        changed, _ = model.step(other, diag=altered)
        for a, b in zip((logits, *diag[0]), (changed, *altered[0])):
            torch.testing.assert_close(a[0, :43], b[0, :43], atol=1e-10, rtol=1e-10)
        for chunks in (ids.split([1, 7, 24, 35, 1, 11], 1), ids.split(1, 1)):
            hidden, pieces = None, []
            for part in chunks:
                if part.size(1) == 1:
                    output, hidden = model.predict(part[:, 0], hidden)
                    output = output[:, None]
                else:
                    output, hidden = model.step(part, hidden)
                pieces.append(output)
            torch.testing.assert_close(torch.cat(pieces, 1), logits, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(hidden[1], memory, atol=1e-10, rtol=1e-10)


@torch.inference_mode()
def test_hybrid_strong_content_match_can_write_while_clocks_stop():
    model, _ = make("hybrid", 7, "dialogue")
    model.double()
    cfg = model.config
    model.phase_actions.weight.zero_()
    model.phase_actions.bias.copy_(torch.tensor([-2., -2., 2.]))
    model.addr[0].fill_(2)
    x = model.emb(torch.tensor([[1], [1]]))
    state = (x.new_zeros(2, 1, cfg.slots, cfg.dv),
             x.new_ones(2, 1, cfg.dk), x.new_zeros(2, 1, 2))
    state[1][1].zero_()
    diag = []
    _, (memory, _, phase) = model._memory(x, state, diag)
    assert diag[0][0][0, 0, 0] > 0
    assert memory[0].any() and not memory[1].any() and not phase.any()


@torch.inference_mode()
def test_contextual_uses_context_only_for_query_and_strength():
    model, _ = make("contextual", 7, "selective")
    model.double()
    ids = torch.arange(46).view(2, 23) % 10
    x = model.emb(ids)
    first = model.layers[0]
    h = x + first.attention(first.attention_norm(first.causal_conv(x)))
    h = h + first.ffn(first.ffn_norm(h))
    expected = {}

    def record(name):
        def hook(module, args):
            expected[name] = args[0]
        return hook

    with model.val.register_forward_pre_hook(record("value")), \
         model.gate.register_forward_pre_hook(record("gate")), \
         model.query.register_forward_pre_hook(record("query")):
        _, (_, state) = model.step(ids)
    torch.testing.assert_close(expected["value"], model.pre(x))
    for key in ("gate", "query"):
        torch.testing.assert_close(expected[key], model.pre(h))
    phase = model.velocities(model.pre(x)).sum(1) % model.config.slots
    torch.testing.assert_close(state[-1].squeeze(1), phase)


@pytest.mark.parametrize("variant", ["contextual", "hybrid", "direct"])
@torch.inference_mode()
def test_explicit_bfloat16_retains_float_memory_and_cursors(variant):
    model, _ = make(variant, 0, "selective")
    model.bfloat16().eval()
    ids = torch.arange(35).view(1, -1) % 10
    logits, state = model.step(ids)
    last, state = model.predict(ids[:, -1], state)
    assert logits.dtype == last.dtype == torch.bfloat16
    assert logits.isfinite().all() and last.isfinite().all()
    memory, pending, phase = state[1]
    assert memory.dtype == phase.dtype == torch.float32
    assert pending.dtype == torch.bfloat16


@torch.inference_mode()
def test_active_only_changes_the_address_and_only_while_advancing():
    model, _ = make("active", 3, "copying")
    parent, _ = make("contextual", 3, "copying")
    for name, val in model.state_dict().items():
        assert torch.equal(val, parent.state_dict()[name])
    content = torch.randn(3, 5, 32) * 2
    position = torch.rand(3, 5, 1) * 32
    v = torch.tensor([0., .5, 1.]).view(3, 1, 1)
    original = parent.address(content, position, v)
    phase = model.phase_mix + model.bias(position)
    scores = model.address(content, position, v)
    torch.testing.assert_close(scores, original * (1 - v) + phase * v)
    torch.testing.assert_close(scores[0], original[0])
    torch.testing.assert_close(scores[2], phase[2])
    ids = torch.randint(10, (3, 93))
    diags = [], []
    a, (_, sa) = model.step(ids, diag=diags[0])
    _, (_, sb) = parent.step(ids, diag=diags[1])
    torch.testing.assert_close(sa[1:], sb[1:])
    torch.testing.assert_close(diags[0][0][0].sum(-1), diags[1][0][0].sum(-1))
    torch.testing.assert_close(a, model(ids).logits, atol=1e-5, rtol=1e-4)


@torch.inference_mode()
def test_read_intervention_keeps_memory_and_writes_identical():
    baseline, _ = make("contextual", 6, "selective")
    read, _ = make("read", 6, "selective")
    ids = torch.randint(0, 10, (4, 97))
    a, b = [], []
    _, (_, original) = baseline.step(ids, diag=a)
    expected, (_, actual) = read.step(ids, diag=b)
    for x, y in zip(original, actual):
        assert torch.equal(x, y)
    assert torch.equal(a[0][0], b[0][0]) and not torch.equal(a[0][1], b[0][1])
    torch.testing.assert_close(expected, read(ids).logits, atol=1e-5, rtol=1e-4)


def test_post_run_checkpoint_and_parent_match(tmp_path):
    from dataclasses import asdict
    from .intervene import derive, verify
    from .train import load, save

    model, _ = make("contextual", 8, "selective")
    source = tmp_path / "selective-contextual-8"
    source.mkdir()
    meta = dict(task="selective", variant="contextual", seed=8, config=asdict(model.config))
    save(source/"config.json", meta)
    (source/"train.jsonl").write_text("{}\n")
    torch.save(dict(model=model.state_dict(), meta=meta, last={}), source/"final.pt")
    for variant in ("read", "active", "margin"):
        derive(source, variant)
        run = tmp_path / f"selective-{variant}-8"
        obj = torch.load(run/"final.pt", weights_only=True)
        verify(run, obj)
        loaded, new = load(run/"final.pt")
        assert new["parent"] == source.name
        assert all(torch.equal(x, y) for x, y in zip(loaded.parameters(), model.parameters(), strict=True))
        obj["model"]["phase_mix"].zero_()
        with pytest.raises(AssertionError):
            verify(run, obj)


@torch.inference_mode()
def test_margin_interpolation_is_conditional_only_on_read_confidence():
    model, _ = make("margin", 1, "selective")
    parent, _ = make("contextual", 1, "selective")
    x = model.emb(torch.tensor([[0, 1, 2, 3, 4]]))
    # Exercise strict read dominance, exact ties, and both competing actions.
    v = x.new_tensor([[[.05, .75], [.45, .45], [.1, .25], [.8, .2], [0., 1.]]])
    model.velocities = lambda z: v
    parent.velocities = lambda z: v
    a, b = [], []
    _, first = model._memory(x, None, a)
    _, other = parent._memory(x, None, b)
    torch.testing.assert_close(first, other, atol=0, rtol=0)
    assert torch.equal(a[0][0], b[0][0])
    r = torch.cat((torch.zeros(1, 1), v[:, :-1, 1].cumsum(1)), dim=1)
    phase = model.phase_mix + model.bias(r[..., None])
    content = model.query(model.pre(x)) @ model.addr.T / math.sqrt(model.config.dk)
    original = torch.logaddexp(content, phase)
    weight = torch.tensor([.55, 0., 0., 0., 1.]).view(1, -1, 1)
    expected = ((1 - weight) * original + weight * phase).softmax(-1)
    torch.testing.assert_close(a[0][1], expected)
