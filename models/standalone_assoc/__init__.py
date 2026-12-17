"""Small controls built from a fresh contextual PhaseLogKV, without changing it."""
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from models.ablate_logkv import restrict
from models.phase_logkv import PhaseLogKV


class WithoutMemory(PhaseLogKV):
    """Keep exactly the selected backbone and eliminate all memory parameters."""
    def __init__(self, source):
        nn.Module.__init__(self)
        self.config = replace(source.config, coefficient=0., budget=0.)
        self.emb, self.layers, self.norm, self.head = source.emb, source.layers, source.norm, source.head

    def _memory(self, source, state, diag, context=None):
        return 0., None


class ContentOnly(PhaseLogKV):
    """Keep the same V, query, strength gate and residual, remove phase routing."""
    def __init__(self, source):
        super().__init__(replace(source.config, budget=0., fallback=False))
        self.load_state_dict(source.state_dict())
        del self.phase_actions, self.phase_mix, self.centres

    def address(self, content, position, advance, *, read=False):
        return content

    def velocities(self, z):
        # Unit multiplier on the strength gate. The two positions are unused.
        v = z.new_zeros((*z.shape[:2], 2), dtype=torch.float32)
        v[..., 0] = 1.
        return v

    def _memory(self, source, state, diag, context=None):
        if state is not None:
            state = (*state, source.new_zeros((source.size(0), 1, 2), dtype=torch.float32))
        recall, (slots, query, _) = super()._memory(source, state, diag, context)
        return recall, (slots, query)


class Relay(PhaseLogKV):
    """A causal per-channel filter only on earlier recalls. No access to raw input."""
    def __init__(self, source, width=3):
        super().__init__(source.config)
        self.load_state_dict(source.state_dict())
        self.taps = nn.Parameter(torch.zeros(source.config.d_model, 1, width))

    def _memory(self, source, state, diag, context=None):
        memory, past = (None, None) if state is None else state
        recall, memory = super()._memory(source, memory, diag, context)
        v = recall.transpose(1, 2)
        width = self.taps.size(-1)
        if past is None:
            past = v.new_zeros(v.size(0), v.size(1), width)
        joined = torch.cat((past, v), -1)
        response = F.conv1d(joined[..., :-1], self.taps, groups=v.size(1))
        return recall + response.transpose(1, 2), (memory, joined[..., -width:].clone())


def configure(model, mode):
    """Use on an unrestricted model. 'point' has no temporal path except memory."""
    if not (model.config.direct and model.config.contextual):
        raise ValueError("Expected a contextual PhaseLogKV")
    if mode == "content":
        model = ContentOnly(model)
        mode = "point"
    if mode == "relay":
        model = Relay(model)
        mode = "point"
    for layer in model.layers:
        layer.attention.recompute_attention = False
    keep = mode.removesuffix("_no")
    model = restrict(model, keep)
    return model if keep == mode else WithoutMemory(model)
