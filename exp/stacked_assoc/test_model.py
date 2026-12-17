"""CPU controls for a stack whose only temporal state is associative memory."""
import pytest
import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_flatten, tree_map

from exp.stacked_assoc import factory
from models.logkv.attention import CausalConvBlock, LogKV, LogKVBlock
from models.phase_logkv import configuration
from models.stacked_assoc import StackedAssoc


def _build(depth, sync=False):
    torch.manual_seed(187)
    config = configuration("margin" if sync else "contextual", 10)
    model = StackedAssoc(config, depth, heads=4, sync=sync).double().eval()
    if sync:
        # Exercise distinct, partially enabled clocks, including at chunk edges.
        with torch.no_grad():
            for block in model.blocks:
                block.memory.transition.uniform_(.05, .8)
                block.memory.signal.normal_(0, .1)
    return model


@pytest.mark.parametrize("task", ["selective", "dialogue", "pcfg", "bytes"])
def test_depth_comparison_has_common_initial_weights(task):
    models = [factory.make(task, name, 3)[0] for name in ("d1", "d2", "d4", "d8")]
    assert [len(m.blocks) for m in models] == [1, 2, 4, 8]
    for short, long in zip(models, models[1:]):
        ref = long.state_dict()
        for name, tensor in short.state_dict().items():
            assert torch.equal(tensor, ref[name]), name
    model = models[-1]
    assert not any(isinstance(m, (LogKVBlock, LogKV, CausalConvBlock)) for m in model.modules())
    # A repeated ModuleList entry would give only one bank of learned addresses.
    assert len({block.memory.addr.data_ptr() for block in model.blocks}) == len(model.blocks)
    assert not torch.equal(model.blocks[0].memory.addr, model.blocks[1].memory.addr)


@pytest.mark.parametrize("mode", ["d1", "d2", "d4", "d8"])
def test_sync_stage_preserves_all_layers(mode):
    phase = factory.make("selective", mode, 8)[0]
    state = phase.state_dict()
    sync = factory.to_sync(mode, state)
    current = sync.state_dict()
    for name, tensor in state.items():
        assert torch.equal(current[name], tensor), name
    for block in sync.blocks:
        mem = block.memory
        assert mem.transition.shape == (4, 2, 2) and not mem.transition.any()
        assert mem.signal.shape == (4, 4, 96) and not mem.signal.any()


@pytest.mark.parametrize("depth", [2, 4, 8])
@pytest.mark.parametrize("sync", [False, True])
@torch.inference_mode()
def test_causal_split_and_single_token_inference(depth, sync):
    model = _build(depth, sync)
    x = torch.randint(10, (2, 83))
    ref = model(x).logits
    torch.testing.assert_close(ref[:, :27], model(x[:, :27]).logits)
    diag = []
    logits, complete = model.step(x, diag=diag)
    torch.testing.assert_close(logits, ref)
    assert len(diag) == depth
    for writes, reads in diag:
        assert writes.shape == reads.shape == (2, 83, 4, 32)
        assert (writes.count_nonzero(-1) <= 4).all()
        torch.testing.assert_close(reads.sum(-1), torch.ones_like(reads[..., 0]))
    parts, state = [], None
    for chunk in x.split([3, 1, 13, 25, 28, 1, 12], 1):
        piece, state = model.step(chunk, state)
        parts.append(piece)
    torch.testing.assert_close(torch.cat(parts, 1), ref)
    torch.testing.assert_close(state, complete)
    _, state = model.step(x[:, :39])
    for t in range(39, 51):
        one, state = model.predict(x[:, t], state)
        torch.testing.assert_close(one, ref[:, t])


@pytest.mark.parametrize("sync", [False, True])
@torch.inference_mode()
def test_cache_is_fixed_size_and_layer_local(sync):
    model = _build(4, sync)
    x = torch.randint(10, (3, 101))
    cache = None
    for chunk in x[:, :94].split([1, 93], dim=1):
        _, cache = model.step(chunk, cache)
        assert isinstance(cache, tuple) and len(cache) == 4
        for layer in cache:
            bank, previous, clocks = layer
            assert bank.shape == (3, 1, 4, 32, 8) and previous.numel() == 3 * 32
            assert sum(t.numel() for t in tree_flatten(clocks)[0]) == 3 * 4 * (4 if sync else 2)
        assert len({layer[0].data_ptr() for layer in cache}) == 4
    untouched = tree_map(torch.clone, cache)
    logits, new = model.step(x[:, 94:], cache)
    torch.testing.assert_close(cache, untouched, rtol=0, atol=0)
    # Erasing one high-layer bank must not change any lower cache.
    cache[-1][0].zero_()
    changed, alternative = model.step(x[:, 94:], cache)
    assert not torch.allclose(logits, changed)
    torch.testing.assert_close(new[:-1], alternative[:-1], rtol=0, atol=0)


@pytest.mark.parametrize("sync", [False, True])
def test_layer_averaged_auxiliary_and_gradients(sync, monkeypatch):
    model = _build(4, sync).train()
    x = torch.randint(10, (3, 47))
    labels = x.roll(-1, 1)
    labels[:, ::3] = -100
    losses = []
    for block in model.blocks:
        memory = block.memory

        def record(*args, original=memory._auxiliary, **kwargs):
            value = original(*args, **kwargs)
            losses.append(value)
            return value

        monkeypatch.setattr(memory, "_auxiliary", record)
    result = model(x, labels=labels)
    assert len(losses) == len(model.blocks)
    torch.testing.assert_close(result.aux, torch.stack(losses).mean())
    expected = F.cross_entropy(result.logits.float().flatten(0, 1), labels.flatten())
    torch.testing.assert_close(result.ce, expected)
    torch.testing.assert_close(result.loss, result.ce + model.config.coefficient * result.aux)
    result.loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and param.grad.isfinite().all(), name
    for block in model.blocks:
        memory = block.memory
        for param in (memory.addr, memory.val.weight, memory.out.weight, memory.phase_actions.weight):
            assert param.grad.abs().sum() > 0


@torch.inference_mode()
def test_lower_recall_contextualizes_upper_addresses():
    model = _build(2)
    x = torch.randint(10, (2, 49))
    before, after = [], []
    model.step(x, diag=before)
    model.blocks[0].memory.out.weight.zero_()
    model.step(x, diag=after)
    torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
    # The first pre-write read comes from empty slots, so the second block
    # can be affected by a suppressed recall only from token two onward.
    for initial, suppressed in zip(before[1], after[1], strict=True):
        torch.testing.assert_close(initial[:, :1], suppressed[:, :1])
        assert not torch.allclose(initial[:, 1:], suppressed[:, 1:])


@pytest.mark.parametrize("task", ["dialogue", "selective"])
def test_uneven_micro_batches_preserve_loss_and_gradients(task):
    from exp.stacked_assoc.train import accumulate

    model, _ = factory.make(task, "d2", 7)
    if task == "selective":
        model = factory.to_sync("d2", model.state_dict())
    model.double().train()
    x = torch.randint(model.config.vocab_size, (7, 41))
    if task == "dialogue":
        labels = torch.randint(24, 40, x.shape)
        # Unequal counts per row including an entirely ignored first microbatch.
        counts = torch.tensor([0, 0, 0, 3, 19, 2, 26])
        labels[torch.arange(x.size(1))[None, :] >= counts[:, None]] = -100
    else:
        labels = x.roll(-1, 1)
        labels[:, :-10] = 0
    whole = accumulate(model, task, x, labels, len(x), device="cpu")
    gradients = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    split = accumulate(model, task, x, labels, 3, device="cpu")
    assert whole[2:] == split[2:]
    torch.testing.assert_close(whole[:2], split[:2], rtol=1e-6, atol=1e-7)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, gradients[name], rtol=1e-5, atol=2e-8, msg=name)


def test_bfloat16_training_preserves_finite_gradients_in_every_bank():
    model = _build(4, True).float().train()
    ids = torch.randint(10, (2, 37))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(ids, labels=ids.roll(-1, 1))
    result.loss.backward()
    for block in model.blocks:
        memory = block.memory
        for p in (memory.val.weight, memory.query.weight, memory.transition, memory.signal):
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
