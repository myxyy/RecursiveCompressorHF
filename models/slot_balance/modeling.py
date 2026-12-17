"""Tied, lagged SoftLogKV with optional routing regularization and sparse writes."""
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from models.soft_logkv.modeling import SoftConfig, SoftLogKV, prefix, _acc


@dataclass(frozen=True)
class BalancedConfig(SoftConfig):
    topk: int = 4
    previous: bool = True
    tied: bool = True
    coefficient: float = 0.
    floor: int = 0
    threshold: float = 0.
    orthogonal: bool = False
    sharp_weight: float = 1.

    def __post_init__(self):
        super().__post_init__()
        if self.dynamic or not (self.tied and self.previous and self.topk):
            raise ValueError("Requires tied lagged addressing, top-k writes and static keys")
        if not 0 <= self.threshold < 1 / self.topk:
            raise ValueError("Choose a threshold below 1/k so a write always survives")
        if self.coefficient < 0 or self.sharp_weight < 0 or not 0 <= self.floor <= self.slots:
            raise ValueError("Invalid routing loss parameters")
        if self.orthogonal and self.slots > self.dk:
            raise ValueError("Orthogonal rows require slots <= dk")


def routing_loss(scores, gate, floor=0, sharp_weight=1.):
    """Negative mutual information per sequence, optionally capping marginal entropy.

    The inputs are dense logits and the effective scalar gate (including the
    first-position mask). Gate weights are constants for this objective.
    """
    p = _acc(scores).softmax(dim=-1)
    g = _acc(gate.detach())
    w = g / g.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def entropy(probs):
        return -(probs * probs.clamp_min(1e-8).log()).sum(-1)

    conditional = (w.squeeze(-1) * entropy(p)).sum(1)
    if sharp_weight != 1.:
        conditional = conditional * sharp_weight
    marginal = entropy((w * p).sum(1))
    if floor:
        marginal = marginal.clamp_max(math.log(floor))
    return (conditional - marginal).mean()


class Result(NamedTuple):
    logits: torch.Tensor
    loss: torch.Tensor | None
    aux: torch.Tensor | None
    ce: torch.Tensor | None


@dataclass
class _Aux:
    value: torch.Tensor | None = None


class BalancedLogKV(SoftLogKV):
    def __init__(self, config, backbone=None):
        super().__init__(config, backbone=backbone)
        if config.orthogonal:
            nn.init.orthogonal_(self.addr, gain=math.sqrt(config.dk))

    def _memory(self, source, state, diag):
        cfg = self.config
        z = self.pre(source)
        query = self.query(z)
        initial = state is None
        memory, previous = (None, torch.zeros_like(query[:, :1])) if initial else state
        delayed = torch.cat((previous, query[:, :-1]), 1)
        scores = _acc(delayed @ self.addr.T) / math.sqrt(cfg.dk)
        top, indices = scores.topk(cfg.topk, dim=-1)
        probs = top.softmax(-1)
        if cfg.threshold:
            probs = (probs - cfg.threshold).relu()
            probs = probs / probs.sum(dim=-1, keepdim=True)
        weights = torch.zeros_like(scores).scatter(-1, indices, probs)
        gate = _acc(self.gate(z)).sigmoid()
        u = weights * gate
        if initial:
            u = torch.cat((torch.zeros_like(u[:, :1]), u[:, 1:]), 1)
        if isinstance(diag, _Aux):
            # In a training forward pass there is no predecessor for token 0.
            diag.value = routing_loss(scores[:, 1:], gate[:, 1:], cfg.floor, cfg.sharp_weight)
        values = _acc(self.val(z))
        a = 1 - u.unsqueeze(-1)
        b = u.unsqueeze(-1) * values.unsqueeze(-2)
        if memory is None:
            memory = torch.zeros_like(b[:, :1])
        b = torch.cat((torch.addcmul(b[:, :1], a[:, :1], memory), b[:, 1:]), 1)
        updated = prefix(a, b)
        before = torch.cat((memory, updated[:, :-1]), 1)
        read = (_acc(query @ self.addr.T) / math.sqrt(cfg.dk)).softmax(-1)
        if diag is not None and not isinstance(diag, _Aux):
            diag.append((u.detach(), read.detach()))
        recalled = (read.unsqueeze(-1) * before).sum(-2)
        return self.out(recalled), (updated[:, -1:].clone(), query[:, -1:].clone())

    def forward(self, input_ids, labels=None):
        info = _Aux() if labels is not None and self.config.coefficient else None
        logits, _ = self._run(input_ids, None, False, info)
        loss = ce = aux = None
        if labels is not None:
            total = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="sum")
            loss = ce = total / (labels != -100).sum().clamp_min(1)
            if info is not None:
                aux = info.value
                loss = ce + self.config.coefficient * aux
        return Result(logits, loss, aux, ce)
