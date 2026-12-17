"""Start from the exact shared-head initialization for each task and seed."""
from pathlib import Path

import torch

from exp.multihead_assoc import factory as shared
from models.independent_assoc import IndependentAssoc
from models.phase_logkv import configuration

ROOT = shared.ROOT.parent / "independent-assoc-20261217"
MODES = ("h2", "h4")


def _model(config, mode, sync=False):
    if mode not in MODES:
        raise ValueError(mode)
    model = IndependentAssoc(config, int(mode[1:]), sync=sync)
    for block in model.layers:
        block.attention.recompute_attention = False
    return model


def make(task, mode, seed):
    source, initial = shared.make(task, mode, seed)
    model = _model(source.config, mode)
    state = source.state_dict()
    state["phase_actions.weight"] = state["phase_actions.weight"].repeat(model.heads, 1)
    state["phase_actions.bias"] = state["phase_actions.bias"].repeat(model.heads)
    state["phase_mix"] = state["phase_mix"].expand_as(model.phase_mix)
    model.load_state_dict(state)
    return model, initial


def to_sync(mode, phase_state):
    model = _model(configuration("margin", 10), mode, True)
    model.load_state_dict(dict(phase_state, transition=torch.zeros_like(model.transition),
                               signal=torch.zeros_like(model.signal)))
    return model


def path(root, task, mode, seed, stage):
    return Path(root) / f"{task}-{mode}-{seed}" / stage / "final.pt"


def load(root, task, mode, seed, stage="phase"):
    obj = torch.load(path(root, task, mode, seed, stage), weights_only=True, map_location="cpu")
    model = _model(configuration("margin", 10), mode, True) if stage == "sync" else make(task, mode, seed)[0]
    model.load_state_dict(obj["model"])
    return model.eval()
