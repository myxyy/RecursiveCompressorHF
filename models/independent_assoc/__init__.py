"""Fixed-width associative memory with independent clocks for each head."""
import torch
from torch import nn

from models.multihead_assoc import MultiHeadAssoc
from models.soft_logkv.modeling import _acc
from models.sync_logkv.modeling import _scan


class IndependentAssoc(MultiHeadAssoc):
    """Split the action policy, positional weight and optional event gate by head."""

    def __init__(self, config, heads=1, *, sync=False):
        if config.independent or config.straight_through:
            raise ValueError("This experiment requires a sparse three-way action softmax")
        super().__init__(config, heads, sync=sync)
        actions = nn.Linear(config.d_model, 3 * heads)
        # Begin at the shared policy. Each head receives its own gradient.
        with torch.no_grad():
            actions.weight.copy_(self.phase_actions.weight.repeat(heads, 1))
            actions.bias.copy_(self.phase_actions.bias.repeat(heads))
        self.phase_actions = actions
        self.phase_mix = nn.Parameter(self.phase_mix.detach().expand(heads, 1).clone())
        if sync:
            self.transition = nn.Parameter(torch.zeros(heads, 2, 2))
            self.signal = nn.Parameter(torch.zeros(heads, 4, config.d_model))

    def velocities(self, z):
        # Normalize over write/read/idle separately, never over the heads.
        with torch.autocast(device_type=z.device.type, enabled=False):
            logits = nn.functional.linear(_acc(z), _acc(self.phase_actions.weight),
                                          _acc(self.phase_actions.bias))
            p = logits.unflatten(-1, (self.heads, 3)).softmax(-1)
            sparse = (p - self.config.cutoff).relu()
            return (sparse / sparse.sum(-1, keepdim=True))[..., :2]

    def _positions(self, z, carry):
        v = self.velocities(z)
        if self.transition is None:
            if carry is None:
                carry = torch.zeros_like(v[:, :1])
            curve = carry + v.cumsum(1)
            write = curve[..., :1]
            read = torch.cat((carry[..., 1:], curve[:, :-1, :, 1:]), 1)
            return v, write, read, curve[:, -1:].remainder(self.config.slots), None

        # Each scan owns its origin, unwrapped read-write gap and last event.
        # Keep the established event recurrence, including across chunk boundaries.
        results = [_scan(v[:, :, h], self.transition[h], self.config.slots,
                         None if carry is None else carry[h]) for h in range(self.heads)]
        write, read, _, states, previous = zip(*results)
        pairs = torch.stack(previous, 2).unsqueeze(-1) * v.unsqueeze(-2)
        # Mean of the head-specific visible signals preserves the original scale.
        signal = pairs.flatten(2).to(self.signal.dtype) @ self.signal.flatten(0, 1)
        return v, torch.stack(write, 2), torch.stack(read, 2), states, signal / self.heads
