"""Pair gain interventions with the same checkpoint and held-out examples."""

import argparse
import fcntl
from pathlib import Path

import torch

from exp.ablate_logkv.evaluate import BATCH
from exp.ablate_logkv.report import gold
from exp.multihead_assoc import copy_eval
from exp.multihead_assoc.audit import TASKS, read
from exp.multihead_assoc.evaluate import store
from exp.sync_logkv.train import digest
from models.gain_assoc import MODES

from . import evaluate, factory

SETTINGS = ("fixed", "mean", "roll")


def settings(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return SETTINGS if mode == "both" else ("fixed",)


@torch.no_grad()
def apply(model, setting):
    """Change only the two scalar gains per head, once on a freshly loaded model."""
    if setting not in settings(model.mode):
        raise ValueError((model.mode, setting))
    for block in model.blocks:
        for gain in (block.memory.strength_gain, block.memory.focus_gain):
            if setting == "fixed":
                gain.fill_(1.0)
            elif setting == "mean":
                gain.copy_(gain.mean(dim=0, keepdim=True))
            else:
                # Pair strength and focus. Each head receives the preceding
                # head's two gains in this layer, with no change to other weights.
                gain.copy_(gain.roll(1, dims=0))


@torch.inference_mode()
def _copy(model, folder, setting):
    case = copy_eval.CASES["many"]
    x, y, pos, chunk = copy_eval._examples("many", case)
    device = next(model.parameters()).device
    predictions = []
    for batch in x.split(BATCH):
        state, parts, finite = None, [], []
        for part in batch.split(chunk, dim=1):
            logits, state = model.step(part.to(device), state)
            finite.append(torch.isfinite(logits).all())
            parts.append(logits.argmax(-1).byte())
        if not torch.stack(finite).all():
            raise FloatingPointError("Nonfinite copy scores")
        predictions.append(torch.cat(parts, 1).cpu()[:, pos])
    answer = torch.cat(predictions)
    scores = copy_eval._score(case, x, y, pos, chunk, answer)
    path = folder / f"{setting}.pt"
    torch.save({"many": answer}, path)
    return {"copy": {"many": scores}, "answers_sha256": digest(path)}


def verify_copy(folder, row):
    """Regenerate aligned inputs and independently recover digits from each turn."""
    path = folder / f"{row['setting']}.pt"
    if digest(path) != row["answers_sha256"]:
        raise ValueError(f"Copy archive changed at {path}")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    case = copy_eval.CASES["many"]
    x, y, pos, chunk = copy_eval._examples("many", case)
    if not torch.equal(y, torch.cat(gold("many", case), 1)):
        raise ValueError("Target mismatch for many")
    if saved.keys() != {"many"} or row["copy"] != {
        "many": copy_eval._score(case, x, y, pos, chunk, saved["many"])
    }:
        raise ValueError(f"Invalid many scores at {path}")


@torch.inference_mode()
def run(root, task, mode, seed, setting):
    """One schedulable GPU job per task, training seed, mode and intervention."""
    if not __debug__:
        raise RuntimeError("Enable assertions for evaluation checks")
    if task not in TASKS or setting not in settings(mode):
        raise ValueError((task, mode, setting))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    stage = "reuse" if task == "selective" else "phase"
    folder = Path(root) / "eval" / f"{task}-{mode}-{seed}" / stage
    folder.mkdir(exist_ok=True, parents=True)
    outfile = folder / f"{setting}.json"
    with outfile.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        weights = factory.path(root, task, mode, seed, stage)
        model = factory.load(root, task, mode, seed, stage).eval()
        before = factory.gains(model)
        apply(model, setting)
        row = {
            "task": task,
            "mode": mode,
            "seed": seed,
            "stage": stage,
            "setting": setting,
            "parameters": sum(p.numel() for p in model.parameters()),
            "weights_sha256": digest(weights),
            "before": before,
            "after": factory.gains(model),
        }
        if outfile.is_file():
            if task != "selective":
                return evaluate._cached(outfile, row, generation=False)
            saved = read(outfile)
            if any(saved[k] != v for k, v in row.items()):
                raise ValueError(f"Conflicting checkpoint or metadata at {outfile}")
            verify_copy(folder, saved)
            return saved
        if task == "selective":
            row.update(_copy(model.cuda(), folder, setting))
            verify_copy(folder, row)
        else:
            row.update(evaluate._measure(model.cuda(), folder, task, generation=False))
        store(outfile, row)
        print(outfile, "complete", flush=True)
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("setting", choices=SETTINGS)
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    run(**vars(parser.parse_args()))
