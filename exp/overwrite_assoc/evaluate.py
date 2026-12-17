"""Paired overwrite probes. Run --generation separately for dialogue."""

import argparse
import fcntl
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from exp.ablate_logkv import transfer
from exp.ablate_logkv.report import gold
from exp.multihead_assoc import copy_eval
from exp.multihead_assoc.audit import TASKS, read
from exp.multihead_assoc.evaluate import store
from exp.multihead_assoc.intervene import FRESH
from exp.stacked_assoc import evaluate as stacked
from exp.stacked_assoc import factory as previous
from exp.stacked_assoc.report import verify_dialogue
from exp.standalone_assoc import bytes_data
from exp.sync_logkv.train import digest

from . import factory

CASES = {**copy_eval.CASES, "repeat": FRESH["repeat"]}


def examples(name, case):
    """The second 128-request probe uses the same 997-token chunks as 'many'."""
    if name == "repeat":
        return *case.examples(), 997
    return copy_eval._examples(name, case)


def copies(model, run):
    """Keep the state across all turns, including canceled answers and pauses."""
    device = next(model.parameters()).device
    results, answers = {}, {}
    for name, case in CASES.items():
        x, y, pos, chunk = examples(name, case)
        predictions = []
        for batch in x.split(16):
            state, pieces, finite = None, [], []
            for part in batch.split(chunk, dim=1):
                logits, state = model.step(part.to(device), state)
                finite.append(torch.isfinite(logits).all())
                pieces.append(logits.argmax(-1).byte())
            if not torch.stack(finite).all():
                raise FloatingPointError(f"Nonfinite scores for {name}")
            predictions.append(torch.cat(pieces, 1).cpu()[:, pos])
        answers[name] = torch.cat(predictions)
        results[name] = copy_eval._score(case, x, y, pos, chunk, answers[name])
        print(run.parent.name, run.name, name, results[name]["all_exact"], flush=True)
    path = run / "answers.pt"
    torch.save(answers, path)
    return {"copy": results, "answers_sha256": digest(path)}


def verify_copy(run, row):
    """Independently parse the digit streams and recount all stored predictions."""
    path = run / "answers.pt"
    if digest(path) != row["answers_sha256"]:
        raise ValueError(f"Copy archive changed at {path}")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved.keys() != CASES.keys() or row["copy"].keys() != CASES.keys():
        raise ValueError(f"Wrong copy probe set at {path}")
    for name, case in CASES.items():
        x, y, pos, chunk = examples(name, case)
        digits = gold("copying" if name == "copying_short" else name, case)
        if not torch.equal(y, torch.cat(digits, dim=1)):
            raise ValueError(f"Target mismatch for {name}")
        if row["copy"][name] != copy_eval._score(case, x, y, pos, chunk, saved[name]):
            raise ValueError(f"Invalid {name} scores at {path}")


def _base_generation(run, meta):
    """Recount the held-key prompts and import the previous fixed-width scores."""
    seed = meta["seed"]
    source = previous.ROOT / "eval" / f"dialogue-d4-{seed}"
    record = source / "result.json"
    old = read(record)
    weights = previous.path(previous.ROOT, "dialogue", "d4", seed, "phase")
    expected = dict(meta, mode="d4")
    if any(old[k] != v for k, v in expected.items()) or digest(weights) != meta["weights_sha256"]:
        raise ValueError(f"Previous weights/metadata conflict at {record}")
    if old["data"] != transfer.examples("dialogue")[1]:
        raise ValueError("Previous dialogue input/target hashes differ")
    protocol = {
        "protocol": "fixed_two_greedy",
        "seed": 50000,
        "streams": 16,
        "length": 65536,
        "chunk": 4096,
    }
    if any(old["feedback"][k] != v for k, v in protocol.items()):
        raise ValueError("Previous greedy prompts or chunking differ")
    if old["held"]["seed"] != 60000 or old["held"]["replicas"] != 16:
        raise ValueError("Previous held-key protocol differs")
    verify_dialogue(source, old)
    shutil.copyfile(source / "held.jsonl", run / "held.jsonl")
    if digest(run / "held.jsonl") != old["held_sha256"]:
        raise ValueError("Invalid copy of held-key transcript")
    fields = ("paired", "feedback", "held", "replay", "held_sha256")
    return dict(source=str(record), source_sha256=digest(record), **{k: old[k] for k in fields})


def _stage(task, stage, generation):
    if generation and task != "dialogue":
        raise ValueError("--generation is only supported for dialogue")
    stage = stage or ("sync" if task == "selective" else "phase")
    if stage != "phase" and task != "selective":
        raise ValueError("Only selective copying has sync or reuse stages")
    return stage


@torch.inference_mode()
def evaluate(root, task, mode, seed, *, stage=None, generation=False):
    if not __debug__:
        raise RuntimeError("Enable assertions to audit the historical evaluation")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    stage = _stage(task, stage, generation)
    run = root / "eval" / f"{task}-{mode}-{seed}" / stage
    run.mkdir(exist_ok=True, parents=True)
    outfile = run / ("generation.json" if generation else "result.json")
    with outfile.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        weights = factory.path(root, task, mode, seed, stage)
        row = {
            "task": task,
            "mode": mode,
            "seed": seed,
            "stage": stage,
            "weights_sha256": digest(weights),
        }
        if outfile.exists():
            saved = read(outfile)
            if any(saved[k] != v for k, v in row.items()):
                raise ValueError(f"Conflicting checkpoint or metadata at {outfile}")
            if generation:
                verify_dialogue(run, saved)
            elif task == "selective":
                verify_copy(run, saved)
            print(outfile, "already evaluated", flush=True)
            return saved
        model = factory.load(root, task, mode, seed, stage).eval()
        row["parameters"] = sum(p.numel() for p in model.parameters())
        if generation:
            # A failed generation cannot leave a partial held.tmp for the next run.
            with TemporaryDirectory(dir=run) as tmp:
                folder = Path(tmp)
                if mode == "base":
                    row.update(_base_generation(folder, row))
                else:
                    row.update(stacked.generate(model.cuda(), folder))
                (folder / "held.jsonl").replace(run / "held.jsonl")
        elif task == "selective":
            row.update(copies(model.cuda(), run))
        else:
            if task == "bytes":
                _, inputs, row["data"] = bytes_data.load()
            else:
                inputs, row["data"] = transfer.examples(task)
            row.update(stacked.score(model.cuda(), run, task, inputs, False))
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
        "--generation",
        action="store_true",
        help="Score SET/GET greedy and held-key generation only, reusing verified d4 for base",
    )
    evaluate(**vars(parser.parse_args()))
