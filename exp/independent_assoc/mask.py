"""Withhold recalled values for 128 consecutive copy requests, one head at a time."""
import argparse
from pathlib import Path

import torch

from exp.multihead_assoc import copy_eval
from exp.multihead_assoc.evaluate import store
from exp.sync_logkv.evaluate import predict
from exp.sync_logkv.train import digest
from . import factory


def recount(file):
    archive = torch.load(file, map_location="cpu", weights_only=True)
    case = copy_eval.CASES["many"]
    args = copy_eval._examples("many", case)
    stats = {}
    for label, answer in archive["answers"].items():
        r = copy_eval._score(case, *args, answer)
        stats[label] = {k:r[k] for k in ("all_exact", "request_exact", "digit_accuracy",
                                         "correct", "digits", "prediction_sha256")}
    return dict(weights_sha256=archive["weights_sha256"], answers_sha256=digest(file), scores=stats)


@torch.inference_mode()
def run(root, mode, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = factory.load(root, "selective", mode, seed, "sync").cuda()
    weights = factory.path(root, "selective", mode, seed, "sync")
    x, _, pos, chunk = copy_eval._examples("many", copy_eval.CASES["many"])
    run = root / "eval" / f"selective-{mode}-{seed}"
    run.mkdir(parents=True, exist_ok=True)
    # Only the value path is changed. The visible movement signals are left on.
    out = model.out.weight.view(model.config.d_model, model.heads, model.value_width)
    original = out.clone()
    answers = {}
    masks = {"intact": [], **{f"off_{h}":[h] for h in range(model.heads)},
             "all_off": list(range(model.heads))}
    for name, off in masks.items():
        out.copy_(original)
        out[:, off] = 0
        answers[name] = predict(model, x, chunk, 16)[:, pos]
    file = run / "mask.pt"
    torch.save(dict(weights_sha256=digest(weights), answers=answers), file)
    result = recount(file)
    store(run / "mask.json", result)
    print(mode, seed, {k:r["all_exact"] for k, r in result["scores"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("mode", choices=factory.MODES)
    p.add_argument("--root", type=Path, default=factory.ROOT)
    run(**vars(p.parse_args()))
