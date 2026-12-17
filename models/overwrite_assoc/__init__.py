"""Convex slot updates for standalone multilayer associative memory."""

import torch
from torch import nn

from models.slot_balance.modeling import _Aux
from models.soft_logkv.modeling import _acc, prefix
from models.stacked_assoc import Block, Memory, StackedAssoc

MODES = ("base", "erase", "sparse", "motion", "replace", "hybrid")
# Threshold probabilities *after* routing to a slot. This threshold is smaller
# than the one for global movement, since the mass is shared across four slots.
CUTOFF = 0.01


def guard_coefficients(keep, write):
    """Clip the smaller coefficient to the complement of the larger one.

    Near the simplex edge the larger value is at least 1/2, so its
    complement is exactly representable in binary floating point.
    In particular, retention rounded to 1 forces a true zero write.
    """
    below = write <= keep
    k = torch.where(below, keep, torch.minimum(keep, 1 - write))
    w = torch.where(below, torch.minimum(write, 1 - keep), write)
    return k, w


def sparse_actions(route, write_logit, erase_logit):
    """Per-slot keep, write and erase probabilities. Unrouted mass means keep."""
    logits = torch.cat((torch.zeros_like(write_logit), write_logit, erase_logit), -1)
    conditional = logits.softmax(-1)
    w = route * conditional[..., 1:2]
    e = route * conditional[..., 2:]
    k = (1 - (w + e) - CUTOFF).relu()
    w, e = (w - CUTOFF).relu(), (e - CUTOFF).relu()
    total = k + w + e
    return k / total, w / total


class OverwriteMemory(Memory):
    monitor = None
    aux_rows = None
    guard = False

    def configure(self, mode):
        self.mode = mode
        if mode in ("erase", "sparse", "replace", "hybrid"):
            self.extra = nn.Linear(self.config.d_model, self.heads)
            nn.init.zeros_(self.extra.weight)
            nn.init.constant_(self.extra.bias, -2.0)
        if mode in ("replace", "hybrid"):
            self.sharpness = nn.Parameter(torch.zeros(self.heads, 1))

    def coefficients(self, scores, features, advance, amount):
        """Return retention, write weight, and the original auxiliary gate."""
        cfg = self.config
        gate = _acc(self.gate(features)).unsqueeze(-1)
        strength = gate.sigmoid()
        if self.mode in ("erase", "sparse", "replace", "hybrid"):
            extra = _acc(self.extra(features)).unsqueeze(-1)
        if self.mode == "motion":
            c, alpha = advance, 1.0
        elif self.mode in ("replace", "hybrid"):
            c = extra.sigmoid()
            if self.mode == "hybrid":
                c = c * advance
            alpha = 2 * self.sharpness.sigmoid()
        else:
            c = None
        g = strength
        if c is not None:
            g = g + (1 - g) * c
            scores = scores * (1 + alpha * c)
        top, indices = scores.topk(cfg.topk, dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, indices, top.softmax(-1))
        write = weights * (g * amount)
        keep = 1 - write
        if self.mode == "erase":
            d = (weights * (extra.sigmoid() * amount) - CUTOFF).relu() / (1 - CUTOFF)
            keep = keep * (1 - d)
        elif self.mode == "sparse":
            keep, write = sparse_actions(weights * amount, gate, extra)
        if self.guard:
            keep, write = guard_coefficients(keep, write)
        return keep, write, strength

    def forward(self, x, state=None, diag=None):
        cfg = self.config
        z = self.pre(x)
        query = self.query(z).unflatten(-1, (self.heads, self.key_width))
        if state is None:
            memory, previous, carry = None, torch.zeros_like(query[:, :1]), None
        else:
            memory, previous, carry = state
        velocity, w, r, carry, signal = self._positions(z, carry)
        delayed = torch.cat((previous, query[:, :-1]), 1)
        base = self._content(delayed)
        advance = velocity[..., :1]
        scores = self.address(base, w, advance)
        confidence = (base.amax(-1, keepdim=True) - self.phase_mix).tanh().relu()
        amount = advance + (1 - advance) * confidence
        keep, write, strength = self.coefficients(scores, z, advance, amount)
        if isinstance(diag, _Aux):
            # Under stream packing the regularizer must see the same original
            # sequences. In particular its travel budget is per sequence.
            parts = (base, strength, velocity)
            if self.aux_rows is not None:
                parts = tuple(v.reshape(self.aux_rows, -1, *v.shape[2:]) for v in parts)
            diag.value = self._auxiliary(*parts)
        a = keep.unsqueeze(-1)
        values = _acc(self.val(z)).unflatten(-1, (self.heads, self.value_width))
        b = write.unsqueeze(-1) * values.unsqueeze(-2)
        if memory is None:
            memory = torch.zeros_like(b[:, :1])
        b = torch.cat((torch.addcmul(b[:, :1], a[:, :1], memory), b[:, 1:]), 1)
        updated = prefix(a, b)
        if self.monitor is not None:
            self.monitor(keep, write, values, updated)
        before = torch.cat((memory, updated[:, :-1]), 1)
        trust = velocity[..., 1:]
        if cfg.read_margin:
            idle = (1 - velocity.sum(-1, keepdim=True)).clamp_min(0.0)
            trust = (trust - torch.maximum(velocity[..., :1], idle)).relu()
        read = self.address(self._content(query), r, trust, read=True).softmax(-1)
        if diag is not None and not isinstance(diag, _Aux):
            diag.append((write.detach(), read.detach()))
        recalled = (read.unsqueeze(-1) * before).sum(-2).flatten(-2)
        output = self.out(recalled.to(self.out.weight.dtype))
        if signal is not None:
            output = output + signal
        return output, (updated[:, -1:].clone(), query[:, -1:].clone(), carry)


class OverwriteBlock(Block):
    def __init__(self, config, heads, sync):
        nn.Module.__init__(self)
        d = config.d_model
        self.memory = OverwriteMemory(config, heads, sync)
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(2 * d, d)


class OverwriteAssoc(StackedAssoc):
    """Same inputs, state layout and output contract as StackedAssoc."""

    def __init__(self, config, depth=4, heads=4, *, mode="erase", sync=False, guard=False):
        nn.Module.__init__(self)
        if mode not in MODES or depth < 1:
            raise ValueError((mode, depth))
        self.mode = mode
        self.config, self.depth, self.heads = config, depth, heads
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        self.norm = nn.RMSNorm(config.d_model, eps=1e-6)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.blocks = nn.ModuleList(OverwriteBlock(config, heads, sync) for _ in range(depth))
        # Keep every shared parameter identical under a given training seed.
        for block in self.blocks:
            block.memory.configure(mode)
            block.memory.guard = guard
