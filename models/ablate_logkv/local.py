"""Attention controls for SyncLogKV, retaining the original projection weights."""

import torch
from torch import nn

from models.logkv.attention import LogKV


class TrimmedAttention(nn.Module):
    """Keep the uncompressed slots of an aligned LogKV block, or only the self slot."""

    # Use the same grouped softmax and head layout as LogKV. The caller supplies
    # exactly one level, so no pooling or cross-block key/value cache is needed.
    _split_heads = LogKV._split_heads
    _merge_heads = LogKV._merge_heads
    _attend_full_contexts = LogKV._attend_full_contexts
    _attend_levels = LogKV._attend_levels
    _grouped_level_attention = LogKV._grouped_level_attention

    def __init__(self, attention, mode):
        super().__init__()
        if mode not in ("local", "self"):
            raise ValueError("Expected 'local' or 'self'")
        if attention.phase_emb is not None:
            raise ValueError("This control requires disabled phase embeddings")
        if mode == "self" and not attention.self_slot:
            raise ValueError("Self-only control requires an existing self slot")
        self.mode = mode
        self.dim = attention.dim
        self.chunk_size = attention.chunk_size
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
        self.self_slot = attention.self_slot
        self.recompute_attention = attention.recompute_attention
        self.level_sign = attention.level_sign
        self.level_decay = None  # The level-zero bias is always zero.
        if mode == "local":
            self.k_norm = attention.k_norm
        self.v_norm, self.lg = attention.v_norm, attention.lg
        if mode == "local":
            self.lq, self.lk = attention.lq, attention.lk
        self.lv, self.lo = attention.lv, attention.lo
        self.train(attention.training)

    def forward(self, x):
        v = self._split_heads(self.lv(x))
        if self.v_norm is not None:
            v = self.v_norm(v)
        if self.mode == "local":
            q = self._split_heads(self.lq(x))
            k = self._split_heads(self.lk(x))
            if self.k_norm is not None:
                k = self.k_norm(k)
            out = self._attend_full_contexts(q, k, v, [(0, k, v)])
        else:
            # A single-slot softmax is identically 1, independent of q and k.
            out = v
        if self.lg is not None:
            out = out * torch.sigmoid(self._split_heads(self.lg(x)))
        return self.lo(self._merge_heads(out, x.size(0)))

    def step(self, x, hidden=None):
        if self.mode == "self":
            return self(x), None
        # The previous tail restores the original absolute alignment of blocks.
        # Only this ≤C−1 token prefix is reprojected. Clone to release the chunk.
        aligned = x if hidden is None else torch.cat((hidden, x), dim=1)
        tail = aligned.size(1) % self.chunk_size
        state = aligned[:, -tail:].clone() if tail else None
        return self(aligned)[:, -x.size(1):], state

    def predict(self, x, hidden=None):
        out, state = self.step(x[:, None], hidden)
        return out[:, 0], state


def trim(attention, mode):
    """Replace a phase-free LogKV attention, reusing the retained submodules."""
    return TrimmedAttention(attention, mode)
