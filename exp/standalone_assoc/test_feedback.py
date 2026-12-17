import json

import pytest
import torch

from exp.streaming.tasks import ASSISTANT, BOS, EOT, OK, VALUES, VOCAB, Dialogue
from .feedback import _decode, _draft, _score, evaluate


class History(torch.nn.Module):
    """The next token depends on all previous tokens, including bad replies."""
    def step(self, block, state):
        total = block.cumsum(1)
        if state is not None:
            total += state
        token = torch.where(block == ASSISTANT, VALUES[0] + total % len(VALUES),
                            EOT + total % 2)
        return torch.nn.functional.one_hot(token, VOCAB).float(), total[:, -1:]


def _serial(seed, length):
    tokens = [BOS]
    env = Dialogue(seed)
    while len(tokens) < length:
        tokens.extend(env.next_turn()[0])
        tokens.append(VALUES[0] + sum(tokens) % len(VALUES))
        tokens.append(EOT + sum(tokens) % 2)
    return tokens[:length]


@pytest.mark.parametrize("chunk", [1, 7, 8, 19, 270])
def test_agrees_with_serial_even_across_split_replies(chunk):
    seed, streams, length = 56, 3, 270
    draft, slots, turns = _draft(seed, streams, length)
    row, _, pos, target = turns.T
    get = target != OK
    assert get.any() and (target[get] != VALUES[0]).any()
    assert draft[row[get], pos[get]].eq(VALUES[0]).all()
    ids = draft.clone()
    verified, _ = _decode(History(), ids, slots, chunk, 100)
    assert verified == length
    assert ids.tolist() == [_serial(seed + i, length) for i in range(streams)]


def test_score_separates_malformed_get_and_set_from_wrong_value():
    ids = torch.tensor([[24, EOT, 24, EOT, 25, OK, OK, EOT, OK, EOT, OK, OK]])
    turns = torch.tensor([[0, 2*i, 2*i, value] for i, value in
                          enumerate([24, 25, 25, 26, OK, OK])])
    scores = _score(ids, turns, 0, 12)
    assert scores["get_count"] == 4
    assert scores["value_accuracy"] == .5
    assert scores["eot_accuracy"] == .75
    assert scores["format_accuracy"] == .5
    assert scores["exact_accuracy"] == .25
    assert scores["set_count"] == 2 and scores["set_exact_correct"] == 1
    assert _score(ids, turns, 8, 12)["exact_accuracy"] is None


def test_incomplete_does_not_score_or_change_the_draft():
    kwargs = dict(streams=2, length=384, chunk=67)
    failed = evaluate(History(), "cpu", **kwargs, max_passes=1)
    assert not failed["converged"] and failed["verified_tokens_per_stream"] == 0
    assert failed["all"] is failed["early"] is failed["late"] is None
    good = evaluate(History(), "cpu", **kwargs, max_passes=32)
    assert good["converged"] and good["all"]["get_count"] > 0
    assert failed == evaluate(History(), "cpu", **kwargs, max_passes=1)
    json.dumps(good, allow_nan=False)


def test_teacher_fills_gold_history_at_boundaries():
    from .paired import teacher
    seed, streams, length = 53, 3, 511
    draft, _, turns = _draft(seed, streams, length)
    gold = draft.clone()
    row, _, pos, target = turns.T
    gold[row, pos] = target
    ref = torch.full_like(gold, -1)
    ref[:, 1:] = History().step(gold, None)[0][:, :-1].argmax(-1)
    scores = teacher(History(), "cpu", streams=streams, seed=seed, length=length, chunk=8)
    assert scores["all"] == _score(ref, turns, 0, length)
    assert scores["late"] == _score(ref, turns, length//2, length)
