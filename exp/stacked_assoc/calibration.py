"""Follow-up for d8 SET/GET. Estimate constant increments on 2048-token contexts."""
import argparse
from pathlib import Path

import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc.audit import LATE, read
from exp.multihead_assoc.evaluate import store
from exp.standalone_assoc import oracle
from exp.sync_logkv.train import digest
from . import context, factory, train


def longer(seed):
    # Skip all 16 batches used to calibrate the primary policy. Use four complete
    # batches at training's maximum length. Keep every position in each row.
    batches = train.batches("dialogue", seed, "phase", {})
    rows, steps = [], []
    for step in range(1, 1601):
        x, _ = next(batches)
        if step > 16 and x.shape[1] == 2048:
            rows.append(x)
            steps.append(step)
            if len(rows) == 4:
                break
    if len(rows) != 4:
        raise RuntimeError("Missing 2048-token calibration batches")
    x = torch.cat(rows)
    return (x, torch.ones_like(x, dtype=torch.bool)), steps


@torch.inference_mode()
def run(root, seeds):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data, info = transfer.examples("dialogue")
    for seed in seeds:
        folder = root / "eval" / f"dialogue-d8-{seed}"
        ref = read(folder / "measured.json")
        file = factory.path(root, "dialogue", "d8", seed, "phase")
        assert info == ref["data"] and digest(file) == ref["weights_sha256"]
        model = factory.load(root, "dialogue", "d8", seed).cuda()
        sample, steps = longer(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            stats, table = context.measure(model, "dialogue", sample, chunk=256)
        torch.save(table, folder / "long_means.pt")
        with context.freeze(model, table):
            gold = oracle.evaluate(model, "dialogue", data, "cuda")
        result = dict(seed=seed, steps=steps, calibration=stats, weights_sha256=digest(file), gold=gold)
        store(folder / "long.json", result)
        print(seed, gold[LATE]["get_accuracy"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    run(**vars(p.parse_args()))
