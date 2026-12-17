"""Causal stacks of independent associative memory and position-wise SwiGLU."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.independent_assoc import IndependentAssoc
from models.slot_balance.modeling import Result, _Aux


class Memory(nn.Module):
    """Memory primitives shared with IndependentAssoc. No backbone is constructed."""

    _content = IndependentAssoc._content
    _auxiliary = IndependentAssoc._auxiliary
    _positions = IndependentAssoc._positions
    velocities = IndependentAssoc.velocities
    bias = IndependentAssoc.bias
    address = IndependentAssoc.address
    _memory = IndependentAssoc._memory

    def __init__(self, config, heads, sync):
        super().__init__()
        if not (config.contextual and config.fallback and config.content_loss and config.tied
                and not config.independent and not config.straight_through and not config.dynamic):
            raise ValueError("Use the contextual or margin configuration")
        if heads < 1 or config.dk % heads or config.dv % heads:
            raise ValueError("Heads must divide total key and value widths")
        self.config, self.heads = config, heads
        self.key_width, self.value_width = config.dk // heads, config.dv // heads
        d = config.d_model
        self.addr = nn.Parameter(torch.randn(config.slots, config.dk))
        self.pre = nn.RMSNorm(d, eps=1e-6)
        self.query = nn.Linear(d, config.dk, bias=False)
        self.val = nn.Linear(d, config.dv, bias=False)
        self.out = nn.Linear(config.dv, d, bias=False)
        self.gate = nn.Linear(d, heads)
        self.phase_actions = nn.Linear(d, 3 * heads)
        with torch.no_grad():
            # Start with equal action policies and strength gates in a layer.
            self.gate.weight.copy_(self.gate.weight[:1].clone().expand_as(self.gate.weight))
            self.gate.bias.fill_(-2.)
            weight = torch.empty(3, d).normal_(std=.005)
            self.phase_actions.weight.copy_(weight.repeat(heads, 1))
            bias = torch.tensor([config.write_bias, 0., config.idle_bias])
            self.phase_actions.bias.copy_(bias.repeat(heads))
        self.phase_mix = nn.Parameter(torch.full((heads, 1), math.log(config.mix / (1-config.mix))))
        self.register_buffer("centres", torch.arange(config.slots), persistent=False)
        self.transition = nn.Parameter(torch.zeros(heads, 2, 2)) if sync else None
        self.signal = nn.Parameter(torch.zeros(heads, 4, d)) if sync else None

    def forward(self, x, state=None, diag=None):
        # One layer input supplies actions, values, content queries and strengths.
        return self._memory(x, state, diag, context=x)


class Block(nn.Module):
    def __init__(self, config, heads, sync):
        super().__init__()
        d = config.d_model
        self.memory = Memory(config, heads, sync)
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.up = nn.Linear(d, 4*d)
        self.down = nn.Linear(2*d, d)

    def forward(self, x, state, diag):
        recalled, state = self.memory(x, state, diag)
        x = x + recalled
        gate, value = self.up(self.norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate)*value), state


class StackedAssoc(nn.Module):
    """Each layer has a separate memory. Only the previous layer supplies context."""

    def __init__(self, config, depth, heads=4, *, sync=False):
        super().__init__()
        if depth < 1:
            raise ValueError("At least one layer is required")
        self.config, self.depth, self.heads = config, depth, heads
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        self.norm = nn.RMSNorm(config.d_model, eps=1e-6)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.blocks = nn.ModuleList(Block(config, heads, sync) for _ in range(depth))

    def step(self, ids, hidden=None, diag=None):
        if ids.ndim != 2 or not ids.size(1):
            raise ValueError("Expected nonempty [batch, time] inputs")
        states = (None,) * self.depth if hidden is None else hidden
        x = self.emb(ids)
        updated, losses = [], []
        for block, state in zip(self.blocks, states, strict=True):
            x, state = block(x, state, diag)
            updated.append(state)
            if isinstance(diag, _Aux):
                losses.append(diag.value)
        if losses:
            diag.value = torch.stack(losses).mean()
        return self.head(self.norm(x)), tuple(updated)

    def predict(self, ids, hidden=None):
        logits, state = self.step(ids[:, None], hidden)
        return logits[:, 0], state

    def forward(self, input_ids, labels=None):
        aux = _Aux() if labels is not None and self.config.coefficient else None
        logits, _ = self.step(input_ids, diag=aux)
        if labels is None:
            return Result(logits, None, None, None)
        total = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="sum")
        ce = total / (labels != -100).sum().clamp_min(1)
        loss = ce if aux is None else ce + self.config.coefficient * aux.value
        return Result(logits, loss, None if aux is None else aux.value, ce)
