"""Evaluate a fixed final checkpoint without changing its weights or clock."""

import argparse
import hashlib
from pathlib import Path
import time

import torch

from models.trace_logkv import TraceConfig, TraceLogKV
from .copy_eval import evaluate_copy
from .dialogue_eval import evaluate_dialogue
from .train import TASKS, save


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = TraceLogKV(TraceConfig(**saved["meta"]["config"]))
    model.load_state_dict(saved["model"])
    return model.eval(), saved["meta"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--extended", action="store_true", help="Separate 16M evaluation for either copying task")
    p.add_argument("--bf16-weights", action="store_true", help="Use the copy evaluation dtype for dialogue")
    args = p.parse_args()
    if args.extended and args.task == "dialogue":
        p.error("16M evaluation is defined for the copying tasks only")
    if args.bf16_weights and args.task != "dialogue":
        p.error("Copying already uses BF16 weights")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    checkpoint = args.run / "final.pt"
    suffix = "-16m" if args.extended else "-bf16" if args.bf16_weights else ""
    out = args.run / (args.task + suffix)
    model, meta = load(checkpoint)
    if meta["task"] not in (args.task, "joint") and "dialogue" in (meta["task"], args.task):
        p.error("Vocabulary mismatch")
    out.mkdir(exist_ok=False)
    model.cuda()
    if args.bf16_weights:
        model.bfloat16()
    start = time.monotonic()
    if args.task == "dialogue":
        result = evaluate_dialogue(model, out)
    else:
        result = evaluate_copy(model.bfloat16(), args.task, out, extended=args.extended)
    record = dict(task=args.task, train=meta, result=result, weight_dtype=str(model.embedding.weight.dtype),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    save(out / "summary.json", record)
    print(record if args.task == "dialogue" else record["seconds"], flush=True)


if __name__ == "__main__":
    main()
