"""Break down conditional PCFG close-type accuracy by the matching subtree."""

import torch

from exp.streaming import tasks


def _pairs(x, y):
    """Label each true CLOSE across whole streams, including unfinished sentences."""
    if not x[:, 0].eq(tasks.BOS).all() or not torch.equal(x[:, 1:], y[:, :-1]):
        raise ValueError("Expected BOS and one-token-shifted PCFG targets")
    matching = dict(zip(tasks.OPEN, tasks.CLOSE, strict=True))
    gaps, children = [], []
    # Include the target following the very last input in the stack traversal.
    for stream in torch.cat((x[:, 1:], y[:, -1:]), dim=1).tolist():
        gap = [-1] * len(stream)
        nonleaf = [False] * len(stream)
        stack = []
        last_close = -1
        for pos, token in enumerate(stream):
            if token in matching:
                stack.append((pos, matching[token]))
            elif token in tasks.CLOSE:
                if not stack or stack[-1][1] != token:
                    raise ValueError("Unmatched PCFG close token")
                start, _ = stack.pop()
                gap[pos] = pos - start - 1
                # Any intervening close ended a child or a deeper descendant.
                nonleaf[pos] = last_close > start
                last_close = pos
        gaps.append(gap)
        children.append(nonleaf)
    return torch.tensor(gaps), torch.tensor(children)


def breakdown(x, y, scores, windows):
    """Group by target index, even when the paired OPEN predates the window."""
    if (x.ndim != 2 or x.shape != y.shape or scores.ndim != 3 or
            scores.shape[:2] != x.shape or scores.size(2) <= tasks.CLOSE[-1]):
        raise ValueError("Misaligned PCFG inputs, targets or logits")
    x, y = x.cpu(), y.cpu()
    gap, nonleaf = _pairs(x, y)
    lo, hi = tasks.CLOSE[0], tasks.CLOSE[-1] + 1
    hit = scores[..., lo:hi].argmax(-1).cpu() + lo == y
    rows = {}
    for a, b in windows:
        if not 0 <= a < b <= x.size(1):
            raise ValueError("Invalid PCFG window")
        distance, child = gap[:, a:b], nonleaf[:, a:b]
        close = distance >= 0

        def stats(mask):
            subset = mask & close
            n = int(subset.sum())
            k = int((subset & hit[:, a:b]).sum())
            return dict(count=n, correct=k, accuracy=k/n if n else None)

        rows[f"{a}-{b}"] = {
            "by_gap": {
                "0-6": stats(distance <= 6),
                "7-31": stats((distance >= 7) & (distance <= 31)),
                "32+": stats(distance >= 32),
            },
            "by_children": {"leaf": stats(~child), "nonleaf": stats(child)},
        }
    return rows
