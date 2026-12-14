"""Official Mamba-2 and LogKV, in serial stages or alternating residual blocks.

Both layouts share embeddings/output weights and optionally add a LogKV convolution.
Interleaved pairs materialize the Mamba residual before LogKV, with one final
backbone normalization after the last pair. Serial behavior remains unchanged.
"""
import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from models.logkv.attention import LogKVBlock, CausalConvBlock
from models.mamba2.modeling import Mamba2LM
from models.mamba2.streaming import mixer_step, rms_norm
from models.mamba2_logkv.configuration import Mamba2LogKVConfig


class Mamba2LogKVLM(Mamba2LM):
    config_class = Mamba2LogKVConfig

    def __init__(self, config):
        super().__init__(config)
        # Use LogKV's native module initialization; do not reinitialize the
        # officially initialized Mamba backbone or tied embedding/head.
        self.logkv_layers = nn.ModuleList([
            LogKVBlock(config.d_model, config.chunk_size, config.d_ff, config.num_heads,
                       config.phase_emb, config.phase_levels, config.learnable_decay,
                       config.gated_attention, config.kv_norm, config.level_amplify,
                       config.v_norm_only, config.self_slot, conv_kernel_size=0)
            for _ in range(config.num_logkv_layers)
        ])
        self.logkv_norm = (nn.Identity() if config.hybrid_layout == "interleaved"
                           else nn.RMSNorm(config.d_model))
        # Initialize shared weights exactly as the no-conv model, then add
        # independent conv blocks without changing the caller's RNG stream.
        if config.conv_kernel_size:
            with torch.random.fork_rng(devices=[]):
                for block in self.logkv_layers:
                    block.causal_conv = CausalConvBlock(config.d_model, config.conv_kernel_size)
        self.post_init()

    def _interleaved(self, input_ids, hidden=None, *, streaming=False, reference=False):
        """Materialize each Mamba residual before the following LogKV block.

        Each pair is x <- x + Mamba(norm(x)), then a complete LogKV block.
        The official backbone final norm is applied once after all pairs.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have shape (batch, positive length)")
        count = len(self.logkv_layers)
        if hidden is None:
            hidden = {'mamba': [None] * count, 'logkv': [None] * count}
        if (not isinstance(hidden, dict) or set(hidden) != {'mamba', 'logkv'}
                or any(len(hidden[k]) != count for k in ('mamba', 'logkv'))):
            raise ValueError("One Mamba and LogKV state per pair is required")
        x = self.backbone.embedding(input_ids)
        states = {'mamba': [], 'logkv': []}
        for i, (block, logkv) in enumerate(zip(self.backbone.layers, self.logkv_layers)):
            residual = x if x.dtype == torch.float64 else x.float()
            norm_input = residual.to(block.norm.weight.dtype)
            u = (block.norm(norm_input) if x.is_cuda and not reference else
                 rms_norm(norm_input, block.norm.weight, block.norm.eps))
            if streaming:
                y, state = mixer_step(block.mixer, u, hidden['mamba'][i], reference=reference)
                states['mamba'].append(state)
            else:
                y = block.mixer(u)
            x = (residual + y).to(u.dtype)
            if streaming:
                x, state = logkv.step(x, hidden['logkv'][i])
                states['logkv'].append(state)
            else:
                x = logkv(x)
        x = x.to(self.backbone.norm_f.weight.dtype)
        x = (self.backbone.norm_f(x) if x.is_cuda and not reference else
             rms_norm(x, self.backbone.norm_f.weight, self.backbone.norm_f.eps))
        return self.lm_head(x), states if streaming else None

    def step(self, input_ids, hidden=None, *, reference=False):
        if self.config.hybrid_layout == 'interleaved':
            return self._interleaved(input_ids, hidden, streaming=True, reference=reference)
        if hidden is None:
            mamba_state, logkv_state = None, [None] * len(self.logkv_layers)
        else:
            if not isinstance(hidden, dict) or set(hidden) != {'mamba', 'logkv'}:
                raise ValueError("Hybrid state requires mamba and logkv entries")
            mamba_state, logkv_state = hidden['mamba'], hidden['logkv']
            if len(logkv_state) != len(self.logkv_layers):
                raise ValueError("One LogKV state per LogKV layer is required")
        x, mamba_state = self.step_features(input_ids, mamba_state, reference=reference)
        next_logkv = []
        for layer, state in zip(self.logkv_layers, logkv_state):
            x, state = layer.step(x, state)
            next_logkv.append(state)
        return self.lm_head(self.logkv_norm(x)), {'mamba': mamba_state, 'logkv': next_logkv}

    def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, **kwargs):
        if past_key_values is None and not use_cache and input_ids.is_cuda:
            # Keep the official Mamba-2 full-sequence training path.
            if self.config.hybrid_layout == 'interleaved':
                logits, hidden = self._interleaved(input_ids)
            else:
                x = self.backbone(input_ids)
                for layer in self.logkv_layers:
                    x = layer(x)
                logits, hidden = self.lm_head(self.logkv_norm(x)), None
        else:
            logits, hidden = self.step(input_ids, past_key_values)
        loss = None
        if labels is not None:
            loss = (nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                                labels.reshape(-1), ignore_index=-100)
                    if (labels != -100).any() else logits.float().sum() * 0)
        return CausalLMOutputWithPast(loss=loss, logits=logits,
                                     past_key_values=hidden if use_cache else None)
