"""Check close-type groups at the bin edges and across stream windows."""

import pytest
import torch

from exp.streaming import tasks
from exp.trace_logkv import pcfg_gold
from .pcfg_depth import breakdown


def test_gap_boundaries_and_final_target():
    o, c, w = tasks.OPEN, tasks.CLOSE, tasks.WORDS[0]
    stream = []
    for i, gap in enumerate((6, 7, 31)):
        stream += [o[i]] + [w] * gap + [c[i], tasks.END]
    # Root has exactly 32 intervening tokens, including a child with empty body.
    stream += [o[3], o[0], c[0]] + [w] * 30 + [c[3]]
    x = torch.tensor([[tasks.BOS] + stream[:-1]])
    y = torch.tensor([stream])
    logits = torch.nn.functional.one_hot(y, tasks.VOCAB).float()
    logits[0, stream.index(c[1]), c[0]] = 2
    logits[0, -1, c[2]] = 2
    logits[..., w] = 3  # The unrestricted prediction never closes a pair.
    end = len(stream)
    first, last = breakdown(x, y, logits, [(0, end - 1), (end - 1, end)]).values()
    assert first["by_gap"] == {
        "0-6": dict(count=2, correct=2, accuracy=1),
        "7-31": dict(count=2, correct=1, accuracy=.5),
        "32+": dict(count=0, correct=0, accuracy=None),
    }
    assert first["by_children"]["leaf"] == dict(count=4, correct=3, accuracy=.75)
    assert first["by_children"]["nonleaf"]["count"] == 0
    assert last["by_children"]["nonleaf"] == dict(count=1, correct=0, accuracy=0)
    assert last["by_gap"]["32+"] == last["by_children"]["nonleaf"]


def test_breakdown_totals_on_gold_streams():
    x, y, _ = pcfg_gold.examples(1024, replicas=4)
    logits = torch.nn.functional.one_hot(x, tasks.VOCAB).float()
    windows = ((0, 89), (700, 1024))
    rows = breakdown(x, y, logits, windows)
    for a, b in windows:
        close = torch.isin(y[:, a:b], torch.tensor(tasks.CLOSE))
        pred = logits[:, a:b, tasks.CLOSE].argmax(-1) + tasks.CLOSE[0]
        correct = close & (pred == y[:, a:b])
        for groups in rows[f"{a}-{b}"].values():
            assert sum(v["count"] for v in groups.values()) == int(close.sum())
            assert sum(v["correct"] for v in groups.values()) == int(correct.sum())


def test_bad_alignment_or_unmatched_pair():
    x = torch.tensor([[tasks.BOS, tasks.OPEN[0]]])
    y = torch.tensor([[tasks.OPEN[0], tasks.CLOSE[1]]])
    scores = torch.zeros(1, 2, tasks.VOCAB)
    with pytest.raises(ValueError, match="Unmatched"):
        breakdown(x, y, scores, [(0, 2)])
    with pytest.raises(ValueError, match="shifted"):
        breakdown(y, x, scores, [(0, 2)])
