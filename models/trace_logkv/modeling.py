"""TraceLogKV: two bounded, content-dependent traces feeding LogKV attention."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from models.logkv.attention import LogKVBlock
from .traces import ordered, successors


@dataclass(frozen=True)
class TraceConfig:
    vocab_size: int
    d_model: int = 96
    num_heads: int = 4
    num_layers: int = 2
    chunk_size: int = 4
    conv_kernel_size: int = 4
    window: int = 16  # Zero removes the ordered trace, including its fitted clock.
    slots: int = 64
    depth: int = 32

    def __post_init__(self):
        if (self.window < 0 or min(v for k, v in vars(self).items() if k != "window") < 1
                or self.chunk_size < 2 or self.d_model % self.num_heads):
            raise ValueError("Invalid TraceLogKV dimensions")


class Output(NamedTuple):
    logits: torch.Tensor
    loss: torch.Tensor | None


class TraceReader(nn.Module):
    """Learn an event lag distribution and a soft overwrite rule by task CE."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("active", torch.ones(cfg.vocab_size, dtype=torch.bool) if cfg.window else None)
        self.lags = nn.Linear(cfg.d_model, cfg.window) if cfg.window else None
        self.write = nn.Linear(cfg.d_model, 1)
        self.ordered_value = nn.Linear(cfg.d_model, cfg.d_model, bias=False) if cfg.window else None
        self.successor_value = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    @staticmethod
    def mix(ids, weights, values):
        # Bag reduction avoids materializing (batch, length, depth, width).
        table = F.pad(values, (0, 0, 0, 1))
        b, t, _ = ids.shape
        dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        # For small alphabets reduce by symbol before the dense projection.
        if table.size(0) <= 256:
            mass = torch.zeros(b, t, table.size(0), device=ids.device, dtype=dtype)
            mass.scatter_add_(2, ids, weights.to(dtype))
            return mass.to(table.dtype) @ table
        mixed = F.embedding_bag(ids.flatten(0, 1), table.to(dtype), mode="sum",
                                per_sample_weights=weights.to(dtype).flatten(0, 1))
        return mixed.view(b, t, -1).to(values.dtype)

    def forward(self, ids, table, state=None):
        cfg = self.cfg
        time, assoc = (None, None) if state is None else state
        if cfg.window:
            recent, time = ordered(ids, self.active, cfg.window, time)
            lag = self.lags(table).softmax(-1)[ids]
            delay = self.mix(recent, lag, self.ordered_value(table))
        following, assoc = successors(ids, cfg.vocab_size, cfg.slots, cfg.depth, assoc)
        # Newest first. This is a gated overwrite unrolled over a bounded
        # bucket, with an all-zero initial value and zero writes for padding.
        scores = self.write(table).squeeze(-1)
        if scores.dtype in (torch.float16, torch.bfloat16):
            scores = scores.float()
        gate = F.pad(scores.sigmoid(), (0, 1))[following]
        survival = F.pad((1 - gate[..., :-1]).cumprod(-1), (1, 0), value=1)
        recall = self.mix(following, gate * survival, self.successor_value(table))
        if not cfg.window:
            return recall, (None, assoc)
        return delay + recall, (time, assoc)


class TraceLogKV(nn.Module):
    """LogKV with trace-augmented inputs to the first Conv/QKV projections.

    Traces enter the attention path only. Every raw token advances the
    hierarchical compressor, including tokens omitted from the ordered trace.
    """

    def __init__(self, config: TraceConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.embedding = nn.Embedding(config.vocab_size, d)
        self.reader = TraceReader(config)
        self.layers = nn.ModuleList(
            LogKVBlock(d, config.chunk_size, 2 * d, config.num_heads,
                       gated_attention=True, self_slot=True, conv_kernel_size=config.conv_kernel_size)
            for _ in range(config.num_layers)
        )
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.head = nn.Linear(d, config.vocab_size, bias=False)

    @torch.no_grad()
    def fit_clock(self, counts):
        """Fit a frozen unigram clock on training inputs only (one-bit cutoff)."""
        if self.reader.active is None:
            raise ValueError("Ordered trace is disabled")
        if counts.shape != self.reader.active.shape or (counts < 0).any() or counts.sum() <= 0:
            raise ValueError("Need nonnegative vocabulary counts with positive total")
        self.reader.active.copy_(2 * counts <= counts.sum())

    def _run(self, ids, hidden, streaming):
        if ids.ndim != 2 or ids.size(1) < 1:
            raise ValueError("Expected nonempty (batch, length) input")
        traces, states = (None, [None] * len(self.layers)) if hidden is None else hidden
        x = self.embedding(ids)
        memory, traces = self.reader(ids, self.embedding.weight, traces)
        # As in LogKVBlock, except that the residual stream does not receive
        # the memory features directly. Only attention can return them to x.
        block = self.layers[0]
        if streaming:
            conv, attn = (None, None) if states[0] is None else states[0]
            h, conv = block.causal_conv.step(x + memory, conv)
            y, attn = block.attention.step(block.attention_norm(h), attn)
            new = [(conv, attn)]
        else:
            h = block.causal_conv(x + memory)
            y = block.attention(block.attention_norm(h))
        x = x + y
        x = x + block.ffn(block.ffn_norm(x))
        for i, layer in enumerate(self.layers[1:], 1):
            if streaming:
                x, state = layer.step(x, states[i])
                new.append(state)
            else:
                x = layer(x)
        return self.head(self.norm(x)), (traces, new) if streaming else None

    def forward(self, input_ids, labels=None):
        logits, _ = self._run(input_ids, None, False)
        loss = None
        if labels is not None:
            total = F.cross_entropy(logits.float().flatten(0, 1), labels.reshape(-1), reduction="sum")
            loss = total / (labels != -100).sum().clamp_min(1)
        return Output(logits, loss)

    def step(self, input_ids, hidden=None):
        return self._run(input_ids, hidden, True)

    def predict(self, input_ids, hidden=None):
        """Use the LogKV one-token kernels with the same state as step()."""
        traces, states = (None, [None] * len(self.layers)) if hidden is None else hidden
        x = self.embedding(input_ids)
        memory, traces = self.reader(input_ids[:, None], self.embedding.weight, traces)
        block = self.layers[0]
        conv, attn = (None, None) if states[0] is None else states[0]
        h, conv = block.causal_conv.predict(x + memory[:, 0], conv)
        y, attn = block.attention.predict(block.attention_norm(h), attn)
        x = x + y
        x = x + block.ffn(block.ffn_norm(x))
        new = [(conv, attn)]
        for i, layer in enumerate(self.layers[1:], 1):
            x, state = layer.predict(x, states[i])
            new.append(state)
        return self.head(self.norm(x)), (traces, new)
