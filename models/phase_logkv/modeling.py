"""Order-sensitive addressing of the same 32 mild slots."""
from dataclasses import dataclass
import math

import torch
from torch import nn

from models.slot_balance.modeling import BalancedConfig, BalancedLogKV, _Aux, routing_loss
from models.soft_logkv.modeling import _acc, prefix


@dataclass(frozen=True)
class PhaseConfig(BalancedConfig):
    coefficient: float = .01
    sharp_weight: float = .25
    cutoff: float = .08
    precision: float = 2.
    mix: float = .9
    idle_bias: float = 0.
    straight_through: bool = False
    direct: bool = False
    content_loss: bool = False
    compete: bool = False
    budget: float = 0.
    write_bias: float = .5
    independent: bool = False
    fallback: bool = False
    contextual: bool = False
    active_mix: bool = False
    read_mix: bool = False
    read_margin: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.cutoff < 1/3 or not 0 < self.mix < 1 or self.precision <= 0:
            raise ValueError("Invalid phase parameters")
        if self.budget < 0 or self.fallback and not self.compete:
            raise ValueError("Invalid travel budget or fallback mode")
        if self.contextual and (not self.direct or self.placement != "token"):
            raise ValueError("Contextual addresses require direct mode with token values")
        if self.read_margin and not self.read_mix:
            raise ValueError("Read margins require positional read interpolation")
        if (self.active_mix or self.read_mix) and not self.compete:
            raise ValueError("Positional interpolation requires competing proposals")
        if self.pilot_residual:
            raise ValueError("Phase addressing uses the standard LogKV residual")
        if self.threshold:
            raise ValueError("This model uses mild top-k weights")


def configuration(variant, vocab):
    variants = dict(
        context={},
        token=dict(placement="token"),
        sparse=dict(placement="token", idle_bias=.9, cutoff=.18),
        relaxed=dict(placement="token", straight_through=True, precision=1.),
        broad=dict(placement="token", precision=.5),
        early=dict(placement="first"),
    )
    direct = dict(placement="token", direct=True, content_loss=True)
    variants.update(
        direct=direct,
        union=dict(direct, compete=True, mix=.9975),
        bound=dict(direct, compete=True, mix=.9975, budget=10.),
        limit=dict(direct, budget=10.),
        push=dict(direct, budget=10., write_bias=1.4),
        hybrid=dict(direct, compete=True, mix=.9975, budget=10., write_bias=1.4, fallback=True),
        split=dict(direct, budget=10., independent=True, write_bias=1.2, idle_bias=-1.5),
        leak=dict(direct, budget=10., straight_through=True),
        warm=dict(direct, budget=10., independent=True, write_bias=1.2, idle_bias=-1.5,
                  straight_through=True),
        quiet=dict(direct, cutoff=.19, idle_bias=.85, straight_through=True),
        soft=dict(direct, precision=.5),
        diffuse=dict(direct, precision=.5, cutoff=.18, idle_bias=.9),
        focused=dict(direct, cutoff=.12, idle_bias=.55, precision=4.),
        decouple=dict(placement="token", content_loss=True),
    )
    variants["contextual"] = dict(variants["hybrid"], contextual=True)
    variants["active"] = dict(variants["contextual"], active_mix=True)
    variants["read"] = dict(variants["contextual"], read_mix=True)
    variants["margin"] = dict(variants["read"], read_margin=True)
    return PhaseConfig(vocab_size=vocab, **variants[variant])


class PhaseLogKV(BalancedLogKV):
    def __init__(self, config, backbone=None):
        super().__init__(config, backbone)
        self.phase_actions = nn.Linear(config.d_model, 3)
        nn.init.normal_(self.phase_actions.weight, std=.005)
        with torch.no_grad():
            self.phase_actions.bias.copy_(torch.tensor([config.write_bias, 0., config.idle_bias]))
        self.phase_mix = nn.Parameter(torch.tensor(math.log(config.mix / (1 - config.mix))))
        self.register_buffer("centres", torch.arange(config.slots), persistent=False)

    def velocities(self, z):
        # Zeros are essential for long intervals without an event.
        with torch.autocast(device_type=z.device.type, enabled=False):
            logits = nn.functional.linear(_acc(z), _acc(self.phase_actions.weight),
                                          _acc(self.phase_actions.bias))
            if self.config.independent:
                # Factor the advance probability and the direction conditional on it.
                active = (-logits[..., 2:]).sigmoid()
                split = (logits[..., :1] - logits[..., 1:2]).sigmoid()
                p = torch.cat([active * split, active * (1 - split), 1 - active], -1)
            else:
                p = logits.softmax(-1)
            sparse = (p - self.config.cutoff).relu()
            v = sparse / sparse.sum(-1, keepdim=True)
            if self.config.straight_through:
                v = v.detach() + (p - p.detach())
            return v[..., :2]

    def bias(self, x):
        half = self.config.slots / 2
        offset = (x - self.centres + half).remainder(self.config.slots) - half
        return -(self.config.precision * offset.square()).clamp_max(24.)

    def address(self, content, position, advance, *, read=False):
        penalty = self.bias(position)
        if not self.config.compete:
            return torch.lerp(content, penalty, _acc(self.phase_mix).sigmoid())
        phase = penalty + _acc(self.phase_mix)
        combined = torch.logaddexp(content, phase)
        if self.config.active_mix or (read and self.config.read_mix):
            # Moving a cursor increases trust in its own positional proposal.
            return torch.lerp(combined, phase, advance)
        return combined

    def _memory(self, source, state, diag, context=None):
        cfg = self.config
        z = self.pre(source)
        features = self.pre(context) if context is not None else z
        query = self.query(features)
        v = self.velocities(z)
        if state is None:
            memory, previous, phase = None, torch.zeros_like(query[:, :1]), torch.zeros_like(v[:, :1])
        else:
            memory, previous, phase = state
        delayed = torch.cat((previous, query[:, :-1]), 1)
        # Inclusive write and exclusive read, each with its own learned increments.
        curve = phase + v.cumsum(1)
        w = curve[..., :1]
        r = torch.cat((phase[..., 1:], curve[:, :-1, 1:]), 1)
        base = _acc(delayed @ self.addr.T) / math.sqrt(cfg.dk)
        scores = self.address(base, w, v[..., :1])
        top, indices = scores.topk(cfg.topk, dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, indices, top.softmax(-1))
        strength = _acc(self.gate(features)).sigmoid()
        amount = v[..., :1]
        if cfg.fallback:
            # A confident content match can write even when the phase is stationary.
            confidence = (base.amax(-1, keepdim=True) - self.phase_mix).tanh().relu()
            amount = amount + (1 - amount) * confidence
        gate = strength * amount
        u = weights * gate
        if isinstance(diag, _Aux):
            if cfg.content_loss:
                diag.value = routing_loss(base[:, 1:], strength[:, 1:], cfg.floor, cfg.sharp_weight)
            else:
                diag.value = routing_loss(scores, gate, cfg.floor, cfg.sharp_weight)
            if cfg.budget:
                excess = (v.sum((1, 2)) - cfg.slots).relu()
                diag.value = diag.value + cfg.budget * excess.mean() / v.size(1)
        a = 1 - u.unsqueeze(-1)
        b = u.unsqueeze(-1) * _acc(self.val(z)).unsqueeze(-2)
        if memory is None:
            memory = torch.zeros_like(b[:, :1])
        b = torch.cat((torch.addcmul(b[:, :1], a[:, :1], memory), b[:, 1:]), 1)
        updated = prefix(a, b)
        before = torch.cat((memory, updated[:, :-1]), 1)
        content = _acc(query @ self.addr.T) / math.sqrt(cfg.dk)
        trust = v[..., 1:]
        if cfg.read_margin:
            idle = (1 - v.sum(-1, keepdim=True)).clamp_min(0.)
            trust = (trust - torch.maximum(v[..., :1], idle)).relu()
        logits = self.address(content, r, trust, read=True)
        read = logits.softmax(-1)
        if diag is not None and not isinstance(diag, _Aux):
            diag.append((u.detach(), read.detach()))
        recalled = (read.unsqueeze(-1) * before).sum(-2)
        state = updated[:, -1:].clone(), query[:, -1:].clone(), curve[:, -1:].remainder(cfg.slots)
        return self.out(recalled.to(self.out.weight.dtype)), state

    def _run(self, ids, hidden, streaming, diag):
        if not self.config.direct:
            return super()._run(ids, hidden, streaming, diag)
        if ids.ndim != 2 or not ids.size(1):
            raise ValueError("Expected nonempty [batch, time] inputs")
        states, memory = ([None, None], None) if hidden is None else hidden
        x = h = self.emb(ids)
        new = []
        for i, block in enumerate(self.layers):
            if i == int(self.config.placement != "first"):
                source = h if self.config.placement == "context" else x
                context = h if self.config.contextual else None
                recall, memory = self._memory(source, memory, diag, context)
                h = h + recall
            if streaming:
                conv, attn = (None, None) if states[i] is None else states[i]
                y, conv = block.causal_conv.step(h, conv)
                y, attn = block.attention.step(block.attention_norm(y), attn)
                new.append((conv, attn))
            else:
                y = block.attention(block.attention_norm(block.causal_conv(h)))
            h = h + y
            h = h + block.ffn(block.ffn_norm(h))
        return self.head(self.norm(h)), (new, memory) if streaming else None
