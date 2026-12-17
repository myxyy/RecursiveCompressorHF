"""Test the learned reuse checkpoints with the previous long-stream probes."""

import torch

from exp.multihead_assoc.evaluate import store
from exp.overwrite_assoc import stability as previous
from exp.sync_logkv.train import digest

from . import factory


def stability(root, mode, seed):
    torch.set_float32_matmul_precision("highest")
    stage = "reuse"
    model = factory.load(root, "selective", mode, seed, stage).float().eval().cuda()
    row = {
        "task": "selective",
        "mode": mode,
        "seed": seed,
        "stage": stage,
        "precision": "FP32",
        "weights_sha256": digest(factory.path(root, "selective", mode, seed, stage)),
        "device": torch.cuda.get_device_name(),
        "synthetic": previous.synthetic(),
    }
    row.update(previous.probe(model))
    for block in model.blocks:
        block.memory.guard = True
    row["guarded"] = previous.probe(model)
    dest = root / "eval" / f"selective-{mode}-{seed}" / stage
    dest.mkdir(parents=True, exist_ok=True)
    store(dest / "stability.json", row)
