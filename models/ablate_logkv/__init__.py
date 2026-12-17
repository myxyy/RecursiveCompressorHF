"""Backbone controls for fresh copies of the PhaseLogKV and SyncLogKV models."""
from torch import nn
import torch


class _Bypass(nn.Module):
    def forward(self, x):
        return x

    def step(self, x, state=None):
        return self(x), None


class _Zero(_Bypass):
    def forward(self, x):
        return torch.zeros_like(x)


def restrict(model, mode):
    """Replace both attention paths in place. Always pass a fresh model."""
    if mode == "norecall":
        with torch.no_grad():
            model.out.weight.zero_()
        return model
    for i, block in enumerate(model.layers):
        if mode == "full":
            continue
        if mode in ("local", "self", "point"):
            from .local import trim
            if mode == "point":
                block.causal_conv = _Bypass()
            block.attention = trim(block.attention, "self" if mode == "point" else mode)
        elif mode in ("ffn", "first", "second", "bare"):
            if mode == ("first", "second")[i]:
                continue
            block.causal_conv = _Bypass()
            block.attention_norm = nn.Identity()
            block.attention = _Zero()
            if mode == "bare":
                block.ffn_norm = nn.Identity()
                block.ffn = _Zero()
        else:
            raise ValueError(mode)
    return model
