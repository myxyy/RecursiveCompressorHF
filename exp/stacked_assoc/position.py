"""Transfer the earlier copy intervention as-is to every associative layer."""
import argparse
from pathlib import Path

import torch

from exp.multihead_assoc.evaluate import store
from exp.multihead_assoc.intervene import change
from exp.sync_logkv.train import digest
from . import factory
from .evaluate import copies


@torch.inference_mode()
def run(root, mode, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = factory.load(root, "selective", mode, seed, "sync").cuda()
    for block in model.blocks:
        change(block.memory, "both")
    dest = root / "eval" / f"selective-{mode}-{seed}" / "adjusted"
    dest.mkdir(parents=True, exist_ok=True)
    row = dict(task="selective", mode=mode, seed=seed, stage="sync", intervention="both",
               weights_sha256=digest(factory.path(root, "selective", mode, seed, "sync")))
    row.update(copies(model, dest, False))
    store(dest / "result.json", row)
    print(dest.parent.name, row["copy"]["many"]["all_exact"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("mode", choices=factory.MODES)
    p.add_argument("--root", type=Path, default=factory.ROOT)
    run(**vars(p.parse_args()))
