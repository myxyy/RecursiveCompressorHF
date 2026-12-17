"""Learned synchronization for the contextual and margin variants of PhaseLogKV."""
import math

import torch
from torch import nn

from models.phase_logkv import PhaseLogKV
from models.slot_balance.modeling import _Aux, routing_loss
from models.soft_logkv.modeling import _acc, prefix


def advance(velocity, transition, slots, state=None):
    """Return inclusive write, exclusive read, gates, and compact scan state.

    State is (W mod slots, R-W, last action). Only the shared origin wraps.
    A partial synchronization interpolates unwrapped positions, so independently
    reducing R and W would give a different path at every chunk boundary.
    """
    return _scan(velocity, transition, slots, state)[:4]


def _scan(velocity, transition, slots, state):
    v = _acc(velocity)
    idle = (1 - v.sum(-1, keepdim=True)).clamp_min(0)
    events = transition.size(0) == 2
    actions = v if events else torch.cat((v, idle), -1)
    if state is None:
        origin = gap = torch.zeros_like(v[:, :1, :1])
        last = torch.zeros_like(actions[:, :1])
    else:
        origin, gap, last = state
    # Optional event clock: idle positions retain the previous movement and
    # never fire the gate. This is a second affine scan, not a token filter.
    if events:
        initial = v[:, :1] + idle[:, :1] * last
        history = prefix(idle, torch.cat((initial, v[:, 1:]), 1))
    else:
        history = actions
    prev = torch.cat((last, history[:, :-1]), dim=1)
    with torch.autocast(device_type=v.device.type, enabled=False):
        gate = ((prev @ _acc(transition)) * actions).sum(-1, keepdim=True).clamp(0., 1.)
    w, r = v.split(1, dim=-1)
    write = origin + w.cumsum(1)
    keep = 1 - gate
    delta = r - w
    delta = torch.cat((delta[:, :1] + keep[:, :1] * gap, delta[:, 1:]), dim=1)
    offset = prefix(keep, delta)
    read = torch.cat((origin + gap, (write + offset)[:, :-1]), dim=1)
    carry = (write[:, -1:].remainder(slots), offset[:, -1:].clone(), history[:, -1:].clone())
    return write, read, gate, carry, prev


class SyncLogKV(PhaseLogKV):
    """PhaseLogKV with a learned transition gate and no task inputs."""

    def __init__(self, config, backbone=None, *, skip_idle=False, visible=False):
        if not (config.direct and config.contextual and config.placement == "token"
                and config.fallback and config.content_loss and config.compete):
            raise ValueError("Expected a contextual PhaseLogKV configuration")
        super().__init__(config, backbone)
        size = 2 if skip_idle else 3
        self.transition = nn.Parameter(torch.zeros(size, size))
        if visible and not skip_idle:
            raise ValueError("The movement readout requires skip_idle=True")
        self.signal = nn.Parameter(torch.zeros(4, config.d_model)) if visible else None

    def _memory(self, source, state, diag, context=None):
        # Same addressing, value update, regularizers and readout as PhaseLogKV.
        # Expose the two positions via advance() without mutating the parent.
        cfg = self.config
        z, features = self.pre(source), self.pre(context)
        query = self.query(features)
        velocity = self.velocities(z)
        if state is None:
            memory, previous, carry = None, torch.zeros_like(query[:, :1]), None
        else:
            memory, previous, carry = state
        delayed = torch.cat((previous, query[:, :-1]), 1)
        w, r, _, carry, prev = _scan(velocity, self.transition, cfg.slots, carry)
        base = _acc(delayed @ self.addr.T) / math.sqrt(cfg.dk)
        amount = velocity[..., :1]
        scores = self.address(base, w, amount)
        top, indices = scores.topk(cfg.topk, dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, indices, top.softmax(-1))
        strength = _acc(self.gate(features)).sigmoid()
        confidence = (base.amax(-1, keepdim=True) - self.phase_mix).tanh().relu()
        amount = amount + (1 - amount) * confidence
        u = weights * (strength * amount)
        if isinstance(diag, _Aux):
            diag.value = routing_loss(base[:, 1:], strength[:, 1:], cfg.floor, cfg.sharp_weight)
            if cfg.budget:
                excess = (velocity.sum((1, 2)) - cfg.slots).relu()
                diag.value = diag.value + cfg.budget * excess.mean() / velocity.size(1)
        a = 1 - u.unsqueeze(-1)
        b = u.unsqueeze(-1) * _acc(self.val(z)).unsqueeze(-2)
        if memory is None:
            memory = torch.zeros_like(b[:, :1])
        b = torch.cat((torch.addcmul(b[:, :1], a[:, :1], memory), b[:, 1:]), 1)
        updated = prefix(a, b)
        before = torch.cat((memory, updated[:, :-1]), 1)
        content = _acc(query @ self.addr.T) / math.sqrt(cfg.dk)
        trust = velocity[..., 1:]
        if cfg.read_margin:
            idle = (1 - velocity.sum(-1, keepdim=True)).clamp_min(0.)
            trust = (trust - torch.maximum(velocity[..., :1], idle)).relu()
        read = self.address(content, r, trust, read=True).softmax(-1)
        if diag is not None and not isinstance(diag, _Aux):
            diag.append((u.detach(), read.detach()))
        recalled = (read.unsqueeze(-1) * before).sum(-2)
        state = updated[:, -1:].clone(), query[:, -1:].clone(), carry
        output = self.out(recalled.to(self.out.weight.dtype))
        if self.signal is not None:
            # Expose the same four soft transitions to the second block.
            pairs = (prev.unsqueeze(-1) * velocity.unsqueeze(-2)).flatten(-2)
            output = output + (pairs.to(self.signal.dtype) @ self.signal)
        return output, state
