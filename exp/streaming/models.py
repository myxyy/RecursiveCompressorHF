"""Matched block skeletons: standard LogKV versus full causal attention + RoPE.

Both keep Conv4, sigmoid gate, RMSNorm, SwiGLU and the same initialized weights.
The baseline replaces only attention aggregation and adds fixed RoPE. It never
truncates context. Inference caches grow geometrically, without repeated concat.
"""
import torch
from torch import nn
from torch.nn import functional as F

from models.logkv.configuration import LogKVConfig
from models.logkv.modeling import LogKVLM


class FullAttention(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.num_heads, self.head_dim = source.num_heads, source.head_dim
        for name in ('lq', 'lk', 'lv', 'lo', 'lg'):
            setattr(self, name, getattr(source, name))
        self.register_buffer('inv_freq', 10000.0 ** (-torch.arange(0, self.head_dim, 2).float() / self.head_dim), persistent=False)

    def rope(self, x, offset):
        phase = torch.outer(torch.arange(offset, offset+x.shape[2], device=x.device).float(), self.inv_freq.float())
        cos, sin = phase.cos().to(x.dtype)[None, None], phase.sin().to(x.dtype)[None, None]
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a*cos-b*sin, a*sin+b*cos), dim=-1).flatten(-2)

    def project(self, x, offset):
        b, t, _ = x.shape
        q, k, v = [layer(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
                   for layer in (self.lq, self.lk, self.lv)]
        return self.rope(q, offset), self.rope(k, offset), v

    def output(self, y, x):
        y = y.transpose(1, 2).reshape_as(x)
        if self.lg is not None:
            y = y * self.lg(x).sigmoid()
        return self.lo(y)

    def forward(self, x):
        q, k, v = self.project(x, 0)
        return self.output(F.scaled_dot_product_attention(q, k, v, is_causal=True), x)

    def step(self, x, hidden=None):
        offset = 0 if hidden is None else hidden[2]
        q, k, v = self.project(x, offset)
        end = offset + x.shape[1]
        if hidden is None or hidden[0].shape[2] < end:
            capacity = max(256, 2 ** (end - 1).bit_length())
            kb = k.new_empty(k.shape[0], self.num_heads, capacity, self.head_dim)
            vb = torch.empty_like(kb)
            if hidden is not None:
                kb[:, :, :offset].copy_(hidden[0][:, :, :offset])
                vb[:, :, :offset].copy_(hidden[1][:, :, :offset])
        else:
            kb, vb, _ = hidden
        kb[:, :, offset:end].copy_(k)
        vb[:, :, offset:end].copy_(v)
        mask = None
        if offset and x.shape[1] > 1:
            mask = torch.arange(end, device=x.device)[None, :] <= torch.arange(offset, end, device=x.device)[:, None]
        y = F.scaled_dot_product_attention(q, kb[:, :, :end], vb[:, :, :end],
                                         attn_mask=mask, is_causal=(offset == 0))
        return self.output(y, x), (kb, vb, end)

    def predict(self, x, hidden=None):
        y, hidden = self.step(x[:, None], hidden)
        return y[:, 0], hidden


def build(arch, seed=0, width=256, layers=2):
    torch.manual_seed(seed)
    config = LogKVConfig(vocab_size=64, d_model=width, d_ff=width*2, num_heads=4,
                        num_layers=layers, chunk_size=4, gated_attention=True,
                        self_slot=True, conv_kernel_size=4, phase_emb=False,
                        compression_query='last', compression_key='attention', level_amplify=False,
                        bos_token_id=0, eos_token_id=None, pad_token_id=None)
    model = LogKVLM(config)
    if arch == 'transformer':
        for block in model.layers:
            block.attention = FullAttention(block.attention)
    elif arch != 'logkv':
        raise ValueError(arch)
    return model
