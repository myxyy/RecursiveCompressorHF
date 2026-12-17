"""Measure token-conditional motion, then replace upper clocks by calibrated means."""
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch

from exp.ablate_logkv.transfer import sha
from exp.independent_assoc import clocks


def _layer_stats(ids, counts, velocity):
    """Each observed occurrence is one sample. No smoothing across IDs or heads."""
    v = velocity.double()
    table = v.new_zeros(len(counts), *v.shape[1:]).index_add_(0, ids, v)
    table /= counts.clamp_min(1)[:, None, None]
    table[counts == 0] = torch.nan  # Unseen IDs retain their learned velocities.
    table = table.float()

    def actions(wr):
        return torch.cat([wr, (1 - wr.sum(-1, keepdim=True)).clamp_min(0)], -1)

    live, fixed = actions(v), actions(table[ids].double())
    tv = (live - fixed).abs().sum(-1) * .5
    changed = (live.argmax(-1) != fixed.argmax(-1)).double()
    avg, dt, da = live.mean(0), tv.mean(0), changed.mean(0)
    heads = [dict(head=i, mean_actions=avg[i].tolist(), mean_tv=float(dt[i]),
                  argmax_change=float(da[i])) for i in range(len(avg))]
    return dict(mean_tv=float(dt.mean()), argmax_change=float(da.mean()),
                mean_actions=avg.mean(0).tolist(), per_head=heads), table


@torch.inference_mode()
def measure(model, task, data=None, *, chunk=512):
    """Return layer and head diagnostics, and a CPU [layers,vocab,heads,2] table.

    data is a pair of input IDs and a Boolean scoring mask [batch, time].
    Unscored inputs still supply context. Pass independent training data for
    calibration when evaluating a frozen policy on held-out inputs.
    """
    x, valid = (t.detach().cpu() for t in (data if data is not None else clocks.examples(task)))
    if x.ndim != 2 or valid.shape != x.shape or valid.dtype != torch.bool or not valid.any() or chunk < 1:
        raise ValueError("Expected nonempty masked [batch, time] inputs and a positive chunk length")
    ids = x[valid].long()
    counts = torch.bincount(ids, minlength=model.emb.num_embeddings)
    traces = [[] for _ in model.blocks]

    def capture(values, original, z):
        v = original(z)
        values.append(v.detach().float().cpu())
        return v

    with ExitStack() as stack:
        stack.callback(model.train, model.training)
        model.eval()
        for block, values in zip(model.blocks, traces, strict=True):
            mem = block.memory
            stack.enter_context(patch.object(mem, "velocities", partial(capture, values, mem.velocities)))
        state = None
        for piece in x.split(chunk, dim=1):
            _, state = model.step(piece.to(model.emb.weight.device), state)

    layers, tables = [], []
    for layer, trace in enumerate(traces):
        velocity = torch.cat(trace, dim=1)[valid]
        if not torch.isfinite(velocity).all():
            raise FloatingPointError("Nonfinite clock policy")
        stats, table = _layer_stats(ids, counts, velocity)
        layers.append(dict(layer=layer, **stats))
        tables.append(table)
    table = torch.stack(tables)
    stats = dict(task=task, layers=layers, shape=list(x.shape), chunk=chunk, tokens=len(ids),
                 observed_ids=counts.nonzero().flatten().tolist(), input_sha256=sha(x),
                 mask_sha256=sha(valid), table_sha256=sha(table))
    return stats, table


@contextmanager
def freeze(model, table, layers=None):
    """Temporarily use token means in the selected zero-based layers (default 1+).

    The table must come from a separate calibration pass. IDs with no observations
    use the normal contextual policy. Start fresh sequence caches for each condition.
    """
    selected = tuple(range(1, len(model.blocks)) if layers is None else layers)
    shape = (len(model.blocks), model.emb.num_embeddings, model.blocks[0].memory.heads, 2)
    if tuple(table.shape) != shape:
        raise ValueError(f"Expected a clock table of shape {shape}")
    if len(set(selected)) != len(selected) or any(i not in range(len(model.blocks)) for i in selected):
        raise ValueError("Invalid or duplicate layer index")
    table = table.to(device=model.emb.weight.device, dtype=torch.float32)
    ids = None

    def record(module, args):
        nonlocal ids
        ids = args[0]

    def lookup(values, original, z):
        if ids is None or ids.shape != z.shape[:2]:
            raise ValueError("Clock inputs and token IDs differ")
        fixed = values[ids]
        return torch.where(fixed.isnan(), original(z), fixed)

    with ExitStack() as stack:
        stack.callback(model.emb.register_forward_pre_hook(record).remove)
        for i in selected:
            mem = model.blocks[i].memory
            stack.enter_context(patch.object(mem, "velocities", partial(lookup, table[i], mem.velocities)))
        yield
