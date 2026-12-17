"""LogKV with learned slot addresses and a causal, parallel gated memory."""
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from models.logkv.attention import LogKVBlock


@dataclass(frozen=True)
class SoftConfig:
    vocab_size: int
    placement: str = "context"
    topk: int = 0  # 0 means dense
    dynamic: bool = False
    d_model: int = 96
    slots: int = 32
    dk: int = 32
    dv: int = 32
    previous: bool = False
    tied: bool = False
    pilot_residual: bool = False

    def __post_init__(self):
        if self.placement not in {"first", "token", "context"}:
            raise ValueError("Expected first, token or context")
        if min(self.d_model, self.vocab_size, self.slots, self.dk, self.dv) <= 0 or self.d_model % 4:
            raise ValueError("Invalid dimensions")
        if self.topk < 0 or self.topk > self.slots:
            raise ValueError("topk out of range")
        if self.pilot_residual and self.placement == "first":
            raise ValueError("The pilot uses an unmodified first block")


class Output(NamedTuple):
    logits: torch.Tensor
    loss: torch.Tensor | None


def prefix(a, b):
    """Inclusive scan of m[t] = a[t] * m[t-1] + b[t], starting at zero.

    Compose adjacent affine transforms, scan the half-size sequence, then
    fill in the remaining states. The coefficient broadcasts across features.
    """
    n = a.size(1)
    if n == 1:
        return b
    a0, a1 = a[:, :n-1:2], a[:, 1::2]
    b0, b1 = b[:, :n-1:2], b[:, 1::2]
    odd = prefix(a1 * a0, torch.addcmul(b1, a1, b0))
    rest = torch.addcmul(b[:, 2::2], a[:, 2::2], odd[:, :(n-1)//2])
    even = torch.cat((b[:, :1], rest), 1)
    paired = torch.stack((even[:, :n//2], odd), 2).flatten(1, 2)
    return torch.cat((paired, even[:, -1:]), 1) if n % 2 else paired


def _acc(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


class SoftLogKV(nn.Module):
    """One memory before a LogKV block, with two LogKV blocks total.

    Keys used for writing stay fixed within a sequence. A dynamic contribution
    to read keys is updated together with the stored values in one affine scan.
    """

    def __init__(self, config, backbone=None):
        super().__init__()
        self.config = config
        d = config.d_model
        if backbone is None:
            self.emb = nn.Embedding(config.vocab_size, d)
            self.layers = nn.ModuleList(
                LogKVBlock(d, 4, 2*d, 4, gated_attention=True, self_slot=True, conv_kernel_size=4)
                for _ in range(2))
            self.norm = nn.RMSNorm(d, eps=1e-6)
            self.head = nn.Linear(d, config.vocab_size, bias=False)
        else:
            self.emb, self.layers = backbone.embedding, backbone.layers
            self.norm, self.head = backbone.norm, backbone.head
        self.addr = nn.Parameter(torch.randn(config.slots, config.dk))
        self.pre = nn.RMSNorm(d, eps=1e-6)
        self.query = nn.Linear(d, 2*config.dk, bias=False)
        self.val = nn.Linear(d, config.dv, bias=False)
        self.gate = nn.Linear(d, 1)
        nn.init.constant_(self.gate.bias, -2.)
        self.out = nn.Linear(config.dv, d, bias=False)
        self.key = nn.Linear(d, config.dk, bias=False) if config.dynamic else None
        if config.tied:
            # Keep exactly the same initialization of the read projection.
            self.query.out_features = config.dk
            self.query.weight = nn.Parameter(self.query.weight[config.dk:].detach().clone())

    def _memory(self, source, state, diag):
        cfg = self.config
        z = self.pre(source)
        if cfg.tied:
            w = r = self.query(z)
        else:
            w, r = self.query(z).chunk(2, -1)
        initial = state is None
        if cfg.previous:
            # Pair the previous write address with the current value and gate.
            state, last = (None, torch.zeros_like(w[:, :1])) if initial else state
            pending = w[:, -1:].clone()
            w = torch.cat((last, w[:, :-1]), 1)
        write = _acc(w @ self.addr.T) / math.sqrt(cfg.dk)
        if cfg.topk:
            scores, indices = write.topk(cfg.topk, dim=-1)
            weights = torch.zeros_like(write).scatter(-1, indices, scores.softmax(-1))
        else:
            weights = write.softmax(-1)
        u = weights * _acc(self.gate(z)).sigmoid()
        if initial and cfg.previous:
            u = torch.cat((torch.zeros_like(u[:, :1]), u[:, 1:]), 1)
        payload = _acc(self.val(z))
        if self.key is not None:
            payload = torch.cat((payload, _acc(self.key(z))), -1)
        b = u.unsqueeze(-1) * payload.unsqueeze(-2)
        a = 1 - u.unsqueeze(-1)
        if state is None:
            state = torch.zeros_like(b[:, :1])
        b = torch.cat((torch.addcmul(b[:, :1], a[:, :1], state), b[:, 1:]), 1)
        updated = prefix(a, b)
        before = torch.cat((state, updated[:, :-1]), 1)
        score = _acc(r @ self.addr.T)
        if self.key is not None:
            score = score + (_acc(r).unsqueeze(-2) * before[..., cfg.dv:]).sum(-1)
        read = (score / math.sqrt(cfg.dk)).softmax(-1)
        if diag is not None:
            diag.append((u.detach(), read.detach()))
        recalled = (read.unsqueeze(-1) * before[..., :cfg.dv]).sum(-2)
        final = updated[:, -1:].clone()
        return self.out(recalled), (final, pending) if cfg.previous else final

    def _run(self, ids, hidden, streaming, diag):
        if ids.ndim != 2 or not ids.size(1):
            raise ValueError("Expected nonempty [batch, time] inputs")
        states, memory = ([None, None], None) if hidden is None else hidden
        x = self.emb(ids)
        h = x
        new = []
        for i, block in enumerate(self.layers):
            if i == 0 and self.config.pilot_residual:
                if streaming:
                    h, first_state = block.step(h, states[i])
                    new.append(first_state)
                else:
                    h = block(h)
                continue
            y = h
            if i == int(self.config.placement != "first"):
                source = h if self.config.placement == "context" else x
                recall, memory = self._memory(source, memory, diag)
                y = h + recall
            if streaming:
                conv, attn = (None, None) if states[i] is None else states[i]
                y, conv = block.causal_conv.step(y, conv)
                y, attn = block.attention.step(block.attention_norm(y), attn)
                new.append((conv, attn))
            else:
                y = block.attention(block.attention_norm(block.causal_conv(y)))
            h = h + y
            h = h + block.ffn(block.ffn_norm(h))
        return self.head(self.norm(h)), (new, memory) if streaming else None

    def forward(self, input_ids, labels=None):
        logits, _ = self._run(input_ids, None, False, None)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="sum")
            loss = loss / (labels != -100).sum().clamp_min(1)
        return Output(logits, loss)

    def step(self, ids, hidden=None, diag=None):
        return self._run(ids, hidden, True, diag)

    def predict(self, ids, hidden=None):
        logits, state = self.step(ids[:, None], hidden)
        return logits[:, 0], state
