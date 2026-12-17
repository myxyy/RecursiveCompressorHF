"""Frozen-weight checks of interference between neighboring memory positions."""
import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch

from exp.sync_logkv.stress import Stress
from exp.sync_logkv.evaluate import predict
from exp.sync_logkv.train import digest
from . import copy_eval, factory
from .evaluate import store

# Diagnostics on the original 128 requests. Keep any new confirmation separate.
CHANGES = ("unchanged", "phase_x4", "precision_x2", "both")
FRESH = {
    "repeat": Stress(2719821, 128, 10, 53, [(10, 0, 0)] * 128),
    "mixed": replace(copy_eval.CASES["mixed"], seed=2719822, horizon=71),
    "interrupt": replace(copy_eval.CASES["interrupt"], seed=2719823, horizon=107),
}


def errors(x, y, pred, horizon):
    """For 10-digit repeated requests, separate first-digit and adjacent errors."""
    data = x.reshape(len(x), -1, horizon+20)
    labels = y.reshape(len(y), -1, 10)
    answers = pred.reshape_as(labels)
    failed = answers != labels
    first = data[..., 0] != 0
    wrong = failed.any(-1)
    # The copy clock advances by exactly one per digit in these checkpoints.
    stale = y[:, :-32]
    hit = (y[:, 32:] != pred[:, 32:]) & pred[:, 32:].eq(stale)
    return dict(matches_previous_slot=int(hit.sum()), wrong_before_wrap=int((y[:, :32] != pred[:, :32]).sum()),
                wrong_by_digit=failed.sum((0, 1)).tolist(), starts=int(first.sum()),
                wrong_if_starts=int((first & wrong).sum()),
                wrong_if_delayed=int((~first & wrong).sum()),
                predicts_next=int((failed[..., :-1] & (answers[..., :-1] == labels[..., 1:])).sum()))


def change(model, setting):
    if setting not in CHANGES:
        raise ValueError(setting)
    if setting in ("precision_x2", "both"):
        model.config = replace(model.config, precision=2*model.config.precision)
    if setting in ("phase_x4", "both"):
        with torch.no_grad():
            model.phase_mix.add_(math.log(4))


@torch.inference_mode()
def run(root, seed, mode, confirm=None):
    model = factory.load(root, "selective", mode, seed, "sync").cuda()
    weights = factory.path(root, "selective", mode, seed, "sync")
    original = model.config
    mix = model.phase_mix.clone()
    z = model.pre(model.emb(torch.arange(10, device="cuda").unsqueeze(0)))
    record = dict(mode=mode, seed=seed, weights_sha256=digest(weights),
                  velocities=model.velocities(z)[0].tolist(), transition=model.transition.tolist(),
                  results={})
    cases = FRESH if confirm else {"many": copy_eval.CASES["many"]}
    directory = root/"eval"/f"selective-{mode}-{seed}"
    tag = "confirm" if confirm else "intervene"
    saved = {}
    for name, case in cases.items():
        x, y, pos = case.examples()
        record["results"][name] = {}
        for setting in (("unchanged", confirm) if confirm else CHANGES):
            model.config = original
            model.phase_mix.copy_(mix)
            change(model, setting)
            pred = predict(model, x, 997, 16)[:, pos]
            row = copy_eval._score(case, x, y, pos, 997, pred)
            if name in ("repeat", "many"):
                row["errors"] = errors(x, y, pred, case.horizon)
            saved[name+"-"+setting] = pred
            record["results"][name][setting] = row
            print(mode, seed, name, setting, row["all_exact"], row["request_exact"], flush=True)
    torch.save(saved, directory/(tag+".pt"))
    record["answers_sha256"] = digest(directory/(tag+".pt"))
    store(directory/(tag+".json"), record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("modes", nargs="+")
    p.add_argument("--confirm", choices=CHANGES[1:])
    p.add_argument("--root", type=Path, default=factory.ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for mode in args.modes:
        run(args.root, args.seed, mode, args.confirm)
