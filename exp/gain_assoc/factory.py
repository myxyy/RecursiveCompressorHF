"""Four heads, four layers, and shared parameters matched to the depth study."""

from hashlib import sha256
from pathlib import Path

import torch

from exp.stacked_assoc import factory as previous
from models.gain_assoc import MODES, GainAssoc
from models.phase_logkv import configuration

ROOT = previous.ROOT.parent / "gain-assoc-20261217"
VOCAB = previous.VOCAB


def _model(task, mode, sync=False):
    if mode not in MODES or (sync and task != "selective"):
        raise ValueError(task)
    config = configuration("margin" if sync else "contextual", VOCAB[task])
    return GainAssoc(config, mode=mode, sync=sync)


def make(task, mode, seed):
    torch.manual_seed(seed)
    model = _model(task, mode)
    h = sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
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
    meta = obj["meta"]
    if (meta["task"], meta["seed"], meta["mode"], meta["stage"]) != (task, seed, mode, stage):
        raise ValueError("Checkpoint metadata mismatch")
    model = _model(task, mode, stage != "phase")
    model.load_state_dict(obj["model"])
    return model.eval()


@torch.no_grad()
def gains(model):
    return {
        name: torch.stack(
            [
                getattr(block.memory, name + "_gain").flatten().expand(model.heads)
                for block in model.blocks
            ]
        ).tolist()
        for name in ("strength", "focus")
    }
