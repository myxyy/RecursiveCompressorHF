"""Evaluate a fixed final checkpoint without changing its weights or clock."""

import argparse
import hashlib
from pathlib import Path
import time

import torch

from models.trace_logkv import TraceConfig, TraceLogKV
from .copy_eval import evaluate_copy
from .dialogue_eval import evaluate_dialogue
from .train import ALL_TASKS, COPY, save


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = TraceLogKV(TraceConfig(**saved["meta"]["config"]))
    model.load_state_dict(saved["model"])
    return model.eval(), saved["meta"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("task", choices=ALL_TASKS)
    p.add_argument("--extended", action="store_true", help="Separate 16M evaluation for either copying task")
    p.add_argument("--bf16-weights", action="store_true", help="Use the copy evaluation dtype for dialogue")
    p.add_argument("--dialogue-passes", type=int, default=12,
                   help="Parallel greedy verification passes before sequential fallback")
    args = p.parse_args()
    if args.extended and args.task not in COPY:
        p.error("16M evaluation is defined for the copying tasks only")
    if args.bf16_weights and args.task != "dialogue":
        p.error("--bf16-weights is a dialogue option")
    if args.dialogue_passes < 0 or (args.dialogue_passes != 12 and args.task != "dialogue"):
        p.error("--dialogue-passes must be nonnegative and applies to dialogue only")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    checkpoint = args.run / "final.pt"
    suffix = "-16m" if args.extended else "-bf16" if args.bf16_weights else ""
    out = args.run / (args.task + suffix)
    model, meta = load(checkpoint)
    if args.task not in COPY and model.config.vocab_size < 64:
        p.error("Vocabulary mismatch")
    out.mkdir(exist_ok=False)
    model.cuda()
    if args.bf16_weights:
        model.bfloat16()
    start = time.monotonic()
    if args.task == "pcfg":
        from .pcfg_eval import evaluate_pcfg
        result = evaluate_pcfg(model, out)
    elif args.task == "dialogue":
        result = evaluate_dialogue(model, out, max_passes=args.dialogue_passes)
    else:
        result = evaluate_copy(model.bfloat16(), args.task, out, extended=args.extended)
    record = dict(task=args.task, train=meta, result=result, weight_dtype=str(model.embedding.weight.dtype),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    if args.task == "dialogue":
        record["dialogue_passes"] = args.dialogue_passes
    save(out / "summary.json", record)
    print(record if args.task not in COPY else record["seconds"], flush=True)


if __name__ == "__main__":
    main()
