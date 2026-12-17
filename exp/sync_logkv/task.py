"""Repeated copying requests in a single continuous, position-aligned stream."""
from numbers import Integral

import torch

from exp.variable_memory.task import make_batch


def _positive(n):
    return isinstance(n, Integral) and not isinstance(n, bool) and n > 0


def _requests(lengths, horizons):
    pairs = list(zip(lengths, horizons, strict=True))
    if not pairs or not all(_positive(m) and _positive(t) for m, t in pairs):
        raise ValueError("expected at least one request with positive integer length and horizon")
    return pairs


def make_series(lengths, horizons, batch_size, generator, task="selective-copying"):
    """Draw consecutive requests on CPU, with no separator, state reset or answer feedback."""
    if not _positive(batch_size):
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("expected a CPU torch.Generator")
    pairs = _requests(lengths, horizons)
    requests = [make_batch(task, m, t, 0, batch_size, generator) for m, t in pairs]
    inputs, labels = zip(*requests)
    return torch.cat(inputs, dim=1), torch.cat(labels, dim=1)


def score_series(pred, y, lengths, horizons):
    """Return CPU [batch, requests] exact flags, correct digits and one-ahead hits.

    Only the last M markers of each request count. The one-ahead diagnostic compares
    predictions 1..M-1 with targets 2..M of the same request (zero trials for M=1).
    """
    pairs = _requests(lengths, horizons)
    width = sum(t + 2 * m for m, t in pairs)
    if pred.ndim != 2 or pred.shape != y.shape or not len(y) or y.size(1) != width:
        raise ValueError(f"expected matching nonempty [batch, {width}] inputs")
    if pred.device != y.device:
        raise ValueError("predictions and targets must be on the same device")
    correct, shift = [], []
    end = 0
    for m, t in pairs:
        end += t + 2 * m
        answer = pred[:, end - m:end]
        gold = y[:, end - m:end]
        correct.append((answer == gold).sum(1))
        shift.append((answer[:, :-1] == gold[:, 1:]).sum(1))
    counts = torch.stack(correct, dim=1).cpu()
    sizes = torch.tensor([m for m, _ in pairs], device="cpu")
    return dict(exact=counts == sizes, correct=counts, shift=torch.stack(shift, dim=1).cpu())
