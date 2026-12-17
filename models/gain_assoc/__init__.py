"""Standalone associative memories with bounded, independently learned motion gains."""

import torch
from torch import nn

from models.overwrite_assoc import OverwriteBlock, OverwriteMemory, guard_coefficients
from models.soft_logkv.modeling import _acc
from models.stacked_assoc import StackedAssoc

MODES = ("both", "strength", "focus", "shared")


class GainMemory(OverwriteMemory):
    def configure(self, mode):
        self.mode = mode
        count = 1 if mode == "shared" else self.heads
        for name in ("strength", "focus"):
            key = name + "_gain"
            if mode == name or mode in ("shared", "both"):
                self.register_parameter(key, nn.Parameter(torch.ones(count, 1)))
            else:
                self.register_buffer(key, torch.ones(1, 1), persistent=False)

    def coefficients(self, scores, features, advance, amount):
        # The count for the column dimension is one. Broadcast over batch,
        # time and the slots, keeping each head independent.
        strength = _acc(self.gate(features)).sigmoid().unsqueeze(-1)
        lam = _acc(self.strength_gain).clamp(0.0, 1.0)
        mu = _acc(self.focus_gain).clamp(0.0, 2.0)
        g = strength + (1 - strength) * (advance * lam)
        scaled = scores * (1 + advance * mu)
        top, indices = scaled.topk(self.config.topk, dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, indices, top.softmax(-1))
        write = weights * (g * amount)
        keep = 1 - write
        if self.guard:
            keep, write = guard_coefficients(keep, write)
        return keep, write, strength


class GainBlock(OverwriteBlock):
    def __init__(self, config, heads, sync, mode, guard):
        nn.Module.__init__(self)
        d = config.d_model
        self.memory = GainMemory(config, heads, sync)
        self.memory.configure(mode)
        self.memory.guard = guard
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(2 * d, d)


class GainAssoc(StackedAssoc):
    """State and step API of StackedAssoc; gain parameters are constant across time."""

    def __init__(self, config, depth=4, heads=4, *, mode="both", sync=False, guard=False):
        nn.Module.__init__(self)
        if mode not in MODES or depth < 1:
            raise ValueError((mode, depth))
        self.mode = mode
        self.config, self.depth, self.heads = config, depth, heads
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        self.norm = nn.RMSNorm(config.d_model, eps=1e-6)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.blocks = nn.ModuleList(GainBlock(config, heads, sync, mode, guard) for _ in range(depth))

    @torch.no_grad()
    def project_gains(self):
        """Project after optimizer steps, so out-of-range parameters cannot get stuck."""
        for b in self.blocks:
            b.memory.strength_gain.clamp_(0.0, 1.0)
            b.memory.focus_gain.clamp_(0.0, 2.0)
