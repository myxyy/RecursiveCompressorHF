"""Matched evaluation and intervention on the context-dependent movement policies."""
import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from exp.ablate_logkv import transfer
from exp.independent_assoc import clocks
from exp.multihead_assoc import copy_eval
from exp.multihead_assoc.audit import TASKS, LATE, read
from exp.multihead_assoc.evaluate import store
from exp.multihead_assoc.train import batches
from exp.soft_logkv import dialogue
from exp.standalone_assoc import bytes_data, bytes_eval, feedback, oracle, paired
from exp.sync_logkv.train import digest
from . import context, factory, train


def calibration(task, seed, stage):
    """Use the same initial rows of the training stream across depths. No test tokens."""
    info = read(train.reference(task, seed, stage) / "config.json")
    data = batches(task, seed, stage, info)
    rows = []
    while len(rows) < 256:
        x, _ = next(data)
        rows.extend(x[:, :256].long().unbind(0))
    ids = pad_sequence(rows[:256], batch_first=True, padding_value=-100)
    return ids.clamp_min(0), ids >= 0


def copies(model, run, frozen):
    results, answers = {}, {}
    for name, case in copy_eval.CASES.items():
        if frozen and name not in ("selective_short", "many", "mixed"):
            continue
        x, y, pos, chunk = copy_eval._examples(name, case)
        pred = []
        for batch in x.split(16):
            state, pieces = None, []
            for part in batch.split(chunk, dim=1):
                logits, state = model.step(part.cuda(), state)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite copy scores")
                pieces.append(logits.argmax(-1).byte().cpu())
            pred.append(torch.cat(pieces, 1)[:, pos])
        answers[name] = torch.cat(pred)
        results[name] = copy_eval._score(case, x, y, pos, chunk, answers[name])
        print(run.name, name, results[name]["all_exact"], flush=True)
    file = run / ("frozen.pt" if frozen else "answers.pt")
    torch.save(answers, file)
    return dict(copy=results, answers_sha256=digest(file))


def generate(model, run):
    result = dict(paired=paired.teacher(model, "cuda"))
    f = feedback.evaluate(model, "cuda", max_passes=1200)
    if not f["converged"]:
        raise RuntimeError("Incomplete fixed-width greedy decoding")
    result["feedback"] = f
    print(run.name, "greedy", f["late"]["exact_accuracy"], flush=True)
    tmp = run / "held.tmp"
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result["held"] = dialogue.run_group(model, "cuda", tmp, 60000, 16, None, 4096, 4)
        result["replay"] = dialogue.feedback(model, "cuda", tmp, 16, 4096, 4)
        if result["replay"]["changed"]:
            raise ValueError("Greedy reply mismatch on replay")
    tmp.replace(run / "held.jsonl")
    result["held_sha256"] = digest(run / "held.jsonl")
    return result


def score(model, run, task, inputs, frozen):
    if task == "selective":
        return copies(model, run, frozen)
    if task == "bytes":
        metrics = bytes_eval.evaluate(model, inputs, "cuda")
        print(run.name, frozen, "BPB", metrics["carry"]["0-2048"]["bpb"], flush=True)
        return dict(bytes=metrics)
    gold = oracle.evaluate(model, task, inputs, "cuda")
    metric = "get_accuracy" if task == "dialogue" else "close_accuracy"
    print(run.name, frozen, metric, gold[LATE][metric], flush=True)
    return dict(gold=gold)


@torch.inference_mode()
def evaluate(root, task, mode, seed, *, generation=True):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    stage = "sync" if task == "selective" else "phase"
    model = factory.load(root, task, mode, seed, stage).cuda()
    run = root / "eval" / f"{task}-{mode}-{seed}"
    run.mkdir(parents=True, exist_ok=True)
    row = dict(task=task, mode=mode, seed=seed, stage=stage,
               weights_sha256=digest(factory.path(root, task, mode, seed, stage)),
               parameters=sum(p.numel() for p in model.parameters()))
    inputs = None
    if task == "bytes":
        _, inputs, row["data"] = bytes_data.load()
    elif task != "selective":
        inputs, row["data"] = transfer.examples(task)
    row.update(score(model, run, task, inputs, False))
    store(run / "base.json", row)
    # Compare motion at identical token IDs across contexts. Freeze only upper
    # movement logits' normalized outputs to means from disjoint training data.
    diag = clocks.examples(task)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=task != "selective"):
        row["context"], _ = context.measure(model, task, diag)
        row["calibration"], table = context.measure(model, task, calibration(task, seed, stage), chunk=64)
    torch.save(table, run / "means.pt")
    with context.freeze(model, table):
        row["frozen"] = score(model, run, task, inputs, True)
    store(run / "measured.json", row)
    if task == "dialogue" and generation:
        row.update(generate(model, run))
    if task != "dialogue" or generation:
        store(run / "result.json", row)
    print(run.name, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("task", choices=TASKS)
    p.add_argument("mode", choices=factory.MODES)
    p.add_argument("--root", type=Path, default=factory.ROOT)
    args = p.parse_args()
    # Workers may pick up a ready checkpoint before its place in the queue.
    run = args.root / "eval" / f"{args.task}-{args.mode}-{args.seed}"
    run.mkdir(exist_ok=True, parents=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (run / "result.json").is_file():
            row = read(run / "result.json")
            weights = factory.path(args.root, args.task, args.mode, args.seed, row["stage"])
            if row["weights_sha256"] != digest(weights):
                raise ValueError("Saved evaluation belongs to a different checkpoint")
            print(run.name, "already evaluated")
        else:
            evaluate(**vars(args))
