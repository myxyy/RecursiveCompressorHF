"""CPU checks for the gold-history probes and their reference denominators."""

import torch

from exp.ablate_logkv import transfer
from exp.streaming import tasks
from exp.trace_logkv import pcfg_gold
from .oracle import evaluate


class Scripted(torch.nn.Module):
    def __init__(self, x, logits):
        super().__init__()
        self.x = x
        self.logits = logits

    def step(self, block, cache):
        start = 0 if cache is None else cache
        stop = start + block.size(1)
        assert torch.equal(block, self.x[:, start:stop])
        return self.logits[:, start:stop], stop


def test_get_age_and_overwrites():
    tokens, targets = [tasks.BOS], []
    queries = {}
    for turn in range(132):
        if turn in (1, 8, 9, 32, 33, 128, 129, 131):
            prompt = [tasks.USER, tasks.GET, tasks.KEYS[0], tasks.EOT, tasks.ASSISTANT]
            answer = [tasks.VALUES[int(turn == 131)], tasks.EOT]
            queries[turn] = len(targets) + len(prompt)
        else:
            # Turn 130 overwrites key 0, all intervening SETs write key 1.
            key = tasks.KEYS[0 if turn in (0, 130) else 1]
            value = tasks.VALUES[int(turn == 130)]
            prompt = [tasks.USER, tasks.SET, key, value, tasks.EOT, tasks.ASSISTANT]
            answer = [tasks.OK, tasks.EOT]
        tokens.extend(prompt + answer)
        targets.extend([-100] * len(prompt) + answer)
    x, y = torch.tensor([tokens[:-1]]), torch.tensor([targets])
    predictions = y.clamp_min(0)
    predictions[0, queries[9]] = tasks.OK
    predictions[0, queries[33] + 1] = tasks.OK
    model = Scripted(x, torch.nn.functional.one_hot(predictions, tasks.VOCAB).float())
    data = x, y, None
    edge = queries[128] + 1
    windows = ((0, edge), (edge, x.size(1)))
    rows = evaluate(model, "dialogue", data, "cpu", windows=windows, chunk=13)
    reference = transfer.dialogue(model, data, "cpu", windows, chunk=13)
    for name, row in rows.items():
        assert {k: row[k] for k in reference[name]} == reference[name]
    first, last = rows.values()
    assert (first["get_count"], first["get_correct"]) == (6, 5)
    assert (first["complete_get_count"], first["complete_get_correct"]) == (5, 3)
    assert first["by_age_turns"] == {
        "1-8": dict(count=2, correct=2, accuracy=1.0),
        "9-32": dict(count=2, correct=1, accuracy=0.5),
        "33-128": dict(count=2, correct=2, accuracy=1.0),
        "129+": dict(count=0, correct=0, accuracy=None),
    }
    assert last["by_age_turns"]["129+"]["correct"] == 1
    assert last["by_age_turns"]["1-8"]["correct"] == 1


def test_pcfg_conditional_close_type():
    x, y, legal = pcfg_gold.examples(113, replicas=3)
    logits = torch.zeros(*y.shape, tasks.VOCAB)
    # A word always wins globally. Only the first close is of the wrong type.
    logits[..., tasks.WORDS[0]] = 3
    close = torch.isin(y, torch.tensor(tasks.CLOSE))
    i, j = close.nonzero(as_tuple=True)
    logits[i, j, y[i, j]] = 1
    wrong = tasks.CLOSE[(int(y[i[0], j[0]]) - tasks.CLOSE[0] + 1) % len(tasks.CLOSE)]
    logits[i[0], j[0], wrong] = 2
    model = Scripted(x, logits)
    data = x, y, legal
    rows = evaluate(model, "pcfg", data, "cpu", windows=((0, 113),), chunk=7)
    row = rows["0-113"]
    ref = pcfg_gold.measure(model, data, bounds=(0, 113), chunk=7)["0-113"]
    assert {k: row[k] for k in ref} == ref
    assert row["close_count"] == len(i)
    assert row["close_correct"] == len(i) - 1
    assert row["close_accuracy"] == (len(i) - 1) / len(i)
