"""Identical initialization of embeddings, output, and all common lower layers."""
from hashlib import sha256
from pathlib import Path

import torch

from exp.independent_assoc.factory import ROOT as PREVIOUS
from models.phase_logkv import configuration
from models.stacked_assoc import StackedAssoc

ROOT = PREVIOUS.parent / "stacked-assoc-20261217"
MODES = ("d1", "d2", "d4", "d8")
VOCAB = dict(pcfg=64, dialogue=64, selective=10, bytes=256)


def _model(task, mode, sync=False):
    if mode not in MODES or (sync and task != "selective"):
        raise ValueError((task, mode, sync))
    cfg = configuration("margin" if sync else "contextual", VOCAB[task])
    return StackedAssoc(cfg, int(mode[1:]), heads=4, sync=sync)


def make(task, mode, seed):
    torch.manual_seed(seed)
    model = _model(task, mode)
    h = sha256()
    for v in model.parameters():
        h.update(v.detach().numpy().tobytes())
    return model, h.hexdigest()


def to_sync(mode, phase_state):
    model = _model("selective", mode, True)
    missing, extra = model.load_state_dict(phase_state, strict=False)
    new = {f"blocks.{i}.memory.{key}" for i in range(model.depth) for key in ("transition", "signal")}
    if set(missing) != new or extra:
        raise ValueError((missing, extra))
    return model


def path(root, task, mode, seed, stage):
    return Path(root) / f"{task}-{mode}-{seed}" / stage / "final.pt"


def load(root, task, mode, seed, stage="phase"):
    obj = torch.load(path(root, task, mode, seed, stage), weights_only=True, map_location="cpu")
    model = _model(task, mode, stage == "sync")
    model.load_state_dict(obj["model"])
    return model.eval()
