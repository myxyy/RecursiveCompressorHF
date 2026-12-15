import random

import pytest
import torch

from .models import build
from .tasks import (ASSISTANT, BOS, END, EOT, GET, KEYS, OK, SET, USER, VALUES,
                    Dialogue, Grammar, batch)


def test_grammar_generated_stream_and_recovery():
    source, validator = Grammar(), Grammar()
    rng = random.Random(42)
    endings = 0
    independent_stack = []
    root_closed = False
    for _ in range(20000):
        assert sum(source.distribution().values()) == pytest.approx(1.)
        t = source.sample(rng)
        assert validator.accept(t)
        assert validator.stack == source.stack
        assert len(source.stack) <= 4
        if 1 <= t <= 4:
            assert not root_closed
            independent_stack.append(t)
        elif 5 <= t <= 8:
            assert independent_stack.pop() == t-4
            root_closed = not independent_stack
        elif t == END:
            assert root_closed and not independent_stack
            root_closed = False
        else:
            assert 9 <= t <= 40 and independent_stack and not root_closed
        endings += t == END
    assert endings > 50
    assert not validator.accept(63)
    assert validator.broken
    validator.accept(END)
    assert not validator.broken
    assert validator.accept(1)


def test_grammar_detects_wrong_closer():
    grammar = Grammar()
    assert grammar.accept(2)
    assert not grammar.accept(5)


def test_dialogue_oracle_matches_independent_interpreter():
    env, state = Dialogue(42), {}
    gets = overwrites = 0
    for _ in range(1000):
        prompt, answer, metadata = env.next_turn()
        assert prompt[0] == USER and prompt[-2:] == [EOT, ASSISTANT]
        op, key = prompt[1:3]
        assert key in KEYS
        if op == SET:
            overwrites += key in state
            state[key] = prompt[3]
            assert answer == [OK, EOT]
        else:
            assert op == GET
            assert answer == [state[key], EOT]
            gets += 1
        assert metadata['turns_since_set'] >= 0
    assert gets > 300 and overwrites > 300


def test_shift_and_mask():
    x, y = batch('pcfg', 512, 2, random.Random(12))
    assert (x[:, 0] == BOS).all()
    assert torch.equal(x[:, 1:], y[:, :-1])
    x, y = batch('dialogue', 512, 2, random.Random(12))
    for row, target in zip(x.tolist(), y.tolist()):
        for i in range(511):
            if target[i] != -100:
                assert target[i] == row[i+1]
                assert row[i] == ASSISTANT or (row[i] in VALUES or row[i] == OK)
            if row[i] == ASSISTANT:
                assert target[i] in (*VALUES, OK)
    assert (y != -100).sum() > 200


def test_initialization_is_paired():
    a, b = build('logkv', 5, 32), build('transformer', 5, 32)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


def test_initial_audit_preserves_legacy_hash_and_canonicalizes_order():
    from .summarize import canonical_initial_hash
    from .train import state_hash
    configs=[]
    for arch in ('logkv','transformer'):
        model=build(arch,5,32)
        configs.append(dict(arch=arch,seed=5,width=32,layers=2,
                            initial_state_sha256=state_hash(model)))
    assert configs[0]['initial_state_sha256']!=configs[1]['initial_state_sha256']
    assert canonical_initial_hash(configs[0])==canonical_initial_hash(configs[1])
    configs[0]['initial_state_sha256']='invalid'
    with pytest.raises(AssertionError):
        canonical_initial_hash(configs[0])


def test_transformer_cache_growth():
    model = build('transformer', 0, 32).eval()
    ids = torch.randint(0, 64, (2, 513))
    with torch.inference_mode():
        expected = model(ids).logits
        state, outputs = None, []
        for begin, end in [(0, 255), (255, 258), (258, 513)]:
            output, state = model.step(ids[:, begin:end], state)
            outputs.append(output)
        torch.testing.assert_close(torch.cat(outputs, 1), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('arch', ['transformer', 'logkv'])
def test_forward_cached_and_predict_equivalence(arch):
    torch.set_num_threads(1)
    model = build(arch, 0, 32).eval()
    ids = torch.randint(0, 64, (2, 67))
    with torch.inference_mode():
        expected = model(ids).logits
        state, pieces = None, []
        for begin, end in [(0, 3), (3, 16), (16, 39), (39, 67)]:
            logits, state = model.step(ids[:, begin:end], state)
            pieces.append(logits)
        torch.testing.assert_close(torch.cat(pieces, 1), expected, atol=2e-6, rtol=2e-5)
        state, pieces = None, []
        for token in ids.T:
            logits, state = model.predict(token, state)
            pieces.append(logits)
        torch.testing.assert_close(torch.stack(pieces, 1), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('arch', ['transformer', 'logkv'])
def test_causality_and_finite_gradients(arch):
    model = build(arch, 0, 32).train()
    x, y = batch('dialogue', 65, 2, random.Random(1))
    logits = model(x).logits
    changed = x.clone()
    changed[:, 33:] = 63
    torch.testing.assert_close(model(changed).logits[:, :33], logits[:, :33])
    model(x, labels=y).loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
