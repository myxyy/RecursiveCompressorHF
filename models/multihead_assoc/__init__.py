"""Multi-head associative memory with fixed total key and value widths."""
import math

import torch
from torch import nn

from models.phase_logkv import PhaseLogKV
from models.slot_balance.modeling import _Aux, routing_loss
from models.soft_logkv.modeling import _acc, prefix
from models.sync_logkv.modeling import _scan


class MultiHeadAssoc(PhaseLogKV):
    """Independent content addresses and write gates, with common phase timing."""

    def __init__(self, config, heads=1, *, sync=False):
        if not (config.contextual and config.fallback and config.content_loss):
            raise ValueError("Expected contextual or margin configuration")
        if heads < 1 or config.dk % heads or config.dv % heads:
            raise ValueError("Heads must divide total key and value widths")
        super().__init__(config)
        self.heads = heads
        self.key_width = config.dk // heads
        self.value_width = config.dv // heads
        if heads > 1:
            gate = nn.Linear(config.d_model, heads)
            with torch.no_grad():
                gate.weight.copy_(self.gate.weight.expand_as(gate.weight))
                gate.bias.copy_(self.gate.bias.expand_as(gate.bias))
            self.gate = gate
        self.transition = nn.Parameter(torch.zeros(2, 2)) if sync else None
        self.signal = nn.Parameter(torch.zeros(4, config.d_model)) if sync else None

    def _content(self, query):
        # Flatten (batch, time) to avoid replicating the address table per token.
        batch, length = query.shape[:2]
        q = query.reshape(batch * length, self.heads, self.key_width).transpose(0, 1)
        keys = self.addr.view(self.config.slots, self.heads, self.key_width).permute(1, 2, 0)
        scores = torch.bmm(q, keys).transpose(0, 1)
        return _acc(scores.reshape(batch, length, self.heads, -1)) / math.sqrt(self.key_width)

    def _positions(self, z, carry):
        velocity = self.velocities(z)
        if self.transition is not None:
            w, r, _, carry, previous = _scan(velocity, self.transition, self.config.slots, carry)
            pairs = (previous.unsqueeze(-1) * velocity.unsqueeze(-2)).flatten(-2)
            signal = pairs.to(self.signal.dtype) @ self.signal
        else:
            if carry is None:
                carry = torch.zeros_like(velocity[:, :1])
            curve = carry + velocity.cumsum(1)
            w = curve[..., :1]
            r = torch.cat((carry[..., 1:], curve[:, :-1, 1:]), 1)
            carry = curve[:, -1:].remainder(self.config.slots)
            signal = None
        return velocity.unsqueeze(2), w.unsqueeze(2), r.unsqueeze(2), carry, signal

    def _auxiliary(self, scores, strength, velocity):
        # Estimate MI per sequence and head, average over both axes.
        cfg = self.config
        per_head = scores[:, 1:].transpose(1, 2).flatten(0, 1)
        amount = strength[:, 1:].transpose(1, 2).flatten(0, 1)
        aux = routing_loss(per_head, amount, cfg.floor, cfg.sharp_weight)
        if cfg.budget:
            excess = (velocity.sum((1, 3)) - cfg.slots).relu()
            aux = aux + cfg.budget * excess.mean() / velocity.size(1)
        return aux

    def _memory(self, source, state, diag, context=None):
        cfg = self.config
        z, features = self.pre(source), self.pre(context)
        query = self.query(features).unflatten(-1, (self.heads, self.key_width))
        if state is None:
            memory, previous, carry = None, torch.zeros_like(query[:, :1]), None
        else:
            memory, previous, carry = state
        velocity, w, r, carry, signal = self._positions(z, carry)
        delayed = torch.cat((previous, query[:, :-1]), 1)
        base = self._content(delayed)
        amount = velocity[..., :1]
        scores = self.address(base, w, amount)
        top, indices = scores.topk(cfg.topk, dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, indices, top.softmax(-1))
        strength = _acc(self.gate(features)).sigmoid().unsqueeze(-1)
        confidence = (base.amax(-1, keepdim=True) - self.phase_mix).tanh().relu()
        amount = amount + (1 - amount) * confidence
        u = weights * (strength * amount)
        if isinstance(diag, _Aux):
            diag.value = self._auxiliary(base, strength, velocity)
        # (B, T, H, slots, dv/H). The scan is independent for each head and slot.
        a = 1 - u.unsqueeze(-1)
        values = _acc(self.val(z)).unflatten(-1, (self.heads, self.value_width))
        b = u.unsqueeze(-1) * values.unsqueeze(-2)
        if memory is None:
            memory = torch.zeros_like(b[:, :1])
        b = torch.cat((torch.addcmul(b[:, :1], a[:, :1], memory), b[:, 1:]), 1)
        updated = prefix(a, b)
        before = torch.cat((memory, updated[:, :-1]), 1)
        trust = velocity[..., 1:]
        if cfg.read_margin:
            idle = (1 - velocity.sum(-1, keepdim=True)).clamp_min(0.)
            trust = (trust - torch.maximum(velocity[..., :1], idle)).relu()
        read = self.address(self._content(query), r, trust, read=True).softmax(-1)
        if diag is not None and not isinstance(diag, _Aux):
            diag.append((u.detach(), read.detach()))
        recalled = (read.unsqueeze(-1) * before).sum(-2).flatten(-2)
        output = self.out(recalled.to(self.out.weight.dtype))
        if signal is not None:
            output = output + signal
        return output, (updated[:, -1:].clone(), query[:, -1:].clone(), carry)
