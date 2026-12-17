"""Streaming evaluation. Only token IDs enter the model, including at request boundaries."""
import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import time

import torch

from .task import make_series, score_series
from .train import BASE, ROOT, build, digest, load


@dataclass(frozen=True)
class Case:
    lengths: list[int]
    horizons: list[int]
    batch: int
    seed: int
    task: str = "selective-copying"

    def examples(self):
        return make_series(self.lengths, self.horizons, self.batch,
                           torch.Generator().manual_seed(self.seed), self.task)


CASES = dict(
    pair=Case([10]*2, [128]*2, 256, 2026121609),
    within=Case([7, 4, 10, 6], [13, 91, 1, 54], 256, 513090),
    repeat=Case([10]*16, [128]*16, 128, 513091),
    mixed=Case([8, 10, 6, 4, 9, 5, 7, 10], [1, 31, 125, 9, 98, 3, 8, 2], 256, 513092),
    transfer=Case([10]*8, [128]*8, 128, 513093, "copying"),
    larger=Case([12, 16, 24, 32], [256]*4, 128, 513094),
    long=Case([10]*4, [4097]*4, 32, 513095),
    single=Case([10], [8192], 64, 513096),
)
MODES = ("base", "control", "gate", "gate-hard", "joint", "joint-off",
         "event", "paused", "eventpause", "controlpause", "eventpause-off",
         "visible", "visible-off", "visible-blind")


def prepare(root, parents, variant, mode, seed):
    source, _, change = mode.partition("-")
    if source == "base":
        path = parents / f"selective-{variant}-{seed}" / "final.pt"
        model = build(path)
    else:
        path = root / f"{variant}-{source}-{seed}" / "final.pt"
        model, meta = load(path)
        assert (meta["seed"], meta["variant"], meta["mode"]) == (seed, variant, source)
    with torch.no_grad():
        if change == "hard":
            model.transition.copy_((model.transition >= .5).to(model.transition.dtype))
        elif change == "off":
            model.transition.zero_()
        elif change == "blind":
            model.signal.zero_()
        elif change:
            raise ValueError(mode)
    return model.eval(), path


@torch.inference_mode()
def predict(model, x, chunk, batch_size):
    device = model.addr.device
    answers = []
    for batch in x.split(batch_size):
        state, parts = None, []
        for tokens in batch.split(chunk, dim=1):
            logits, state = model.step(tokens.to(device), state)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite predictions")
            parts.append(logits.argmax(-1).byte().cpu())
        answers.append(torch.cat(parts, dim=1))
    return torch.cat(answers)


def counts(case, pred, targets):
    stats = score_series(pred, targets, case.lengths, case.horizons)
    exact = stats["exact"]
    return dict(n=case.batch, requests=len(case.lengths),
                all_exact=int(exact.all(1).sum()), exact=exact.sum(0).tolist(),
                correct=stats["correct"].sum(0).tolist(), shift=stats["shift"].sum(0).tolist(),
                total_digits=case.batch*sum(case.lengths))


def evaluate(root, parents, seed, variant, modes, chunk, batch_size, cases, suite):
    torch.set_num_threads(1)
    for mode in modes:
        start = time.perf_counter()
        model, path = prepare(root, parents, variant, mode, seed)
        folder = root / suite / f"{variant}-{mode}-{seed}"
        folder.mkdir(parents=True, exist_ok=False)
        model.cuda()
        rows, preds = {}, {}
        velocity = model.velocities(model.pre(model.emb.weight)).detach().cpu().tolist()
        for name, case in cases.items():
            x, y = case.examples()
            preds[name] = predict(model, x, chunk, batch_size)
            rows[name] = counts(case, preds[name], y)
        torch.save(preds, folder / "predictions.pt")
        meta = dict(mode=mode, seed=seed, variant=variant, chunk=chunk, batch_size=batch_size,
                    path=str(path), weights_sha256=digest(path),
                    predictions_sha256=digest(folder/"predictions.pt"),
                    velocity=velocity, transition=model.transition.detach().cpu().tolist(),
                    cases={k: asdict(v) for k,v in cases.items()}, rows=rows,
                    seconds=time.perf_counter()-start)
        (folder/"summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        print(folder.name, {k:v["all_exact"] for k,v in rows.items()},
              round(meta["seconds"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--variant", choices=("contextual", "margin"), default="margin")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--parents", type=Path, default=BASE)
    p.add_argument("--modes", nargs="+", choices=MODES, default=["base", "joint"])
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    evaluate(**vars(p.parse_args()), cases=CASES, suite="eval")
