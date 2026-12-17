"""Exact reuse of common initial tensors and historical one-head checkpoints."""
from pathlib import Path

import torch

from exp.ablate_logkv import train as old
from exp.standalone_assoc import train as prior
from models.multihead_assoc import MultiHeadAssoc
from models.phase_logkv import configuration

ROOT = old.ROOT.parent / "multihead-assoc-20261217"
MODES = ("h1", "h2", "h4")


def _model(config, mode, sync=False):
    if mode not in MODES:
        raise ValueError(mode)
    model = MultiHeadAssoc(config, int(mode[1:]), sync=sync)
    for block in model.layers:
        block.attention.recompute_attention = False
    return model


def make(task, mode, seed):
    source, initial, _ = prior.make(task, "full", seed)
    model = _model(source.config, mode)
    state = source.state_dict()
    for name in ("gate.weight", "gate.bias"):
        state[name] = state[name].expand_as(model.state_dict()[name])
    model.load_state_dict(state, strict=True)
    return model, initial


def to_sync(mode, phase_state):
    model = _model(configuration("margin", 10), mode, True)
    model.load_state_dict(dict(phase_state, transition=torch.zeros_like(model.transition),
                               signal=torch.zeros_like(model.signal)))
    return model


def path(root, task, mode, seed, stage):
    if mode == "h1":
        if stage == "sync":
            return old.adapt.ROOT/f"margin-visible-{seed}"/"final.pt"
        if task == "bytes":
            return prior.ROOT/f"bytes-full-{seed}"/"phase"/"final.pt"
        return old.adapt.BASE/f"{task}-contextual-{seed}"/"final.pt"
    return Path(root)/f"{task}-{mode}-{seed}"/stage/"final.pt"


def load(root, task, mode, seed, stage="phase"):
    file = path(root, task, mode, seed, stage)
    if mode == "h1":
        if stage == "sync":
            return old.adapt.load(file)[0]
        if task == "bytes":
            return prior.restore(file)
        return old.pre.load(file)[0]
    obj = torch.load(file, weights_only=True, map_location="cpu")
    model = _model(configuration("margin", 10), mode, True) if stage == "sync" else make(task, mode, seed)[0]
    model.load_state_dict(obj["model"])
    return model.eval()
