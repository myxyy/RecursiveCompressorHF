"""Causal integer indices for the two bounded memories. No target tensors."""

import torch


def ordered(ids, active, window, state=None):
    """Look up strictly earlier events, newest first. Only this clock can pause."""
    batch, _ = ids.shape
    pad = active.numel()
    if state is None:
        state = ids.new_full((batch, window), pad)  # oldest first
    keep = active[ids]
    count = keep.long().cumsum(1)
    # A distinct scratch cell per inactive position avoids scatter races.
    index = torch.where(keep, count - 1, ids.size(1) + torch.arange(ids.size(1), device=ids.device))
    events = ids.new_full((batch, 2 * ids.size(1)), pad).scatter_(1, index, ids)
    history = torch.cat((state, events[:, :ids.size(1)]), 1)
    past = count - keep.long()
    # Every window ends before the current event, including in a parallel prefill.
    views = history.unfold(1, window, 1)
    rows = torch.arange(batch, device=ids.device)
    return views[rows[:, None], past].flip(-1), views[rows, count[:, -1]]


def successors(ids, vocab_size, slots, depth, state=None):
    """Return the last 'depth' observed successors per hashed token, newest first.

    Each x[t] completes a transition x[t-1] -> x[t] before querying bucket
    x[t]. Sort stably by bucket so the previous depth entries can be gathered
    for all queries in parallel. The final token has no known successor yet.
    """
    batch, length = ids.shape
    if state is None:
        cache = ids.new_full((batch, slots, depth), vocab_size)
        pending = ids.new_full((batch, 1), slots)  # separate invalid bucket
    else:
        cache, pending = state
    buckets = torch.arange(slots, device=ids.device).expand(batch, -1)
    current = ids.remainder(slots)
    # Put both a depth-sized padding prefix and an end cursor in each bucket.
    keys = torch.cat((buckets.repeat_interleave(depth, 1), pending, current, buckets), 1)
    values = torch.cat((cache.flatten(1), ids), 1)
    order = keys.argsort(dim=1, stable=True)
    positions = torch.arange(keys.size(1), device=ids.device).expand_as(keys)
    rank = torch.empty_like(order).scatter_(1, order, positions)
    queries = rank[:, slots * depth + 1:][:, :length]
    # Exclude the last incomplete transition from the cache as well.
    end = rank[:, -slots:] - (current[:, -1:] == buckets).long()
    cursors = torch.cat((queries, end), 1)
    offsets = torch.arange(1, depth + 1, device=ids.device)
    indices = (cursors[..., None] - offsets).flatten(1)
    history = values.gather(1, order.gather(1, indices)).view(batch, -1, depth)
    tail = history[:, length:].flip(-1)
    return history[:, :length], (tail, current[:, -1:].clone())
