"""Evaluate gain variants with the inputs and scoring of the overwrite study."""

import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc.audit import TASKS, read, verify_bytes
from exp.multihead_assoc.evaluate import store
from exp.overwrite_assoc import evaluate as probes
from exp.stacked_assoc import evaluate as stacked
from exp.stacked_assoc.report import verify_dialogue, verify_gold
from exp.standalone_assoc import bytes_data
from exp.sync_logkv.train import digest

from . import factory

# Keep the public audit and input helpers identical across both studies.
CASES = probes.CASES
examples = probes.examples
verify_copy = probes.verify_copy


def _cached(outfile, identity, generation):
    row = read(outfile)
    if any(row[k] != v for k, v in identity.items()):
        raise ValueError(f"Conflicting checkpoint or metadata at {outfile}")
    if generation:
        verify_dialogue(outfile.parent, row)
    elif row["task"] == "selective":
        verify_copy(outfile.parent, row)
    elif row["task"] == "bytes":
        verify_bytes(row, bytes_data.load()[2])
    else:
        verify_gold(row["task"], row)
    return row


def _measure(model, run, task, generation):
    if generation:
        # A failed attempt cannot expose an incomplete transcript to the next worker.
        with TemporaryDirectory(dir=run) as tmp:
            folder = Path(tmp)
            row = stacked.generate(model, folder)
            (folder / "held.jsonl").replace(run / "held.jsonl")
            return row
    if task == "selective":
        return probes.copies(model, run)
    if task == "bytes":
        _, inputs, info = bytes_data.load()
    else:
        inputs, info = transfer.examples(task)
    return {"data": info, **stacked.score(model, run, task, inputs, False)}


@torch.inference_mode()
def evaluate(root, task, mode, seed, *, stage=None, generation=False):
    """Evaluate a finished checkpoint, with score and generation in separate files."""
    if not __debug__:
        raise RuntimeError("Enable assertions for evaluation checks")
    stage = probes._stage(task, stage, generation)
    root = Path(root)
    run = root / "eval" / f"{task}-{mode}-{seed}" / stage
    run.mkdir(exist_ok=True, parents=True)
    outfile = run / ("generation.json" if generation else "result.json")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    with outfile.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        row = {
            "task": task,
            "mode": mode,
            "seed": seed,
            "stage": stage,
            "weights_sha256": digest(factory.path(root, task, mode, seed, stage)),
        }
        if outfile.is_file():
            return _cached(outfile, row, generation)
        model = factory.load(root, task, mode, seed, stage).eval().cuda()
        row["parameters"] = sum(p.numel() for p in model.parameters())
        row.update(_measure(model, run, task, generation))
        store(outfile, row)
        print(outfile, "complete", flush=True)
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("mode", choices=factory.MODES)
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    parser.add_argument("--stage", choices=("phase", "sync", "reuse"))
    parser.add_argument(
        "--generation", action="store_true", help="Score greedy dialogue and held keys only"
    )
    evaluate(**vars(parser.parse_args()))
