"""Apply the original dialogue protocol to a slot-balance checkpoint."""
import argparse
from pathlib import Path
import time

import torch

from exp.soft_logkv.dialogue import run_group, feedback
from exp.streaming.in_domain import data, measure
from exp.trace_logkv.audit import sha
from .train import load, save


@torch.inference_mode()
def evaluate(run):
    checkpoint = run / "final.pt"
    model, meta = load(checkpoint)
    assert meta["task"] == "dialogue"
    model.cuda().eval()
    device = next(model.parameters()).device
    out = run / "dialogue"
    out.mkdir()
    start = time.monotonic()
    checks, hashes = {}, {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = dict(in_domain=measure(model, data("dialogue", 2048), device))
        for name, seed, replicas, length in [("free", 50000, 4, 65536), ("stress", 60000, 16, None)]:
            path = out / (name + ".jsonl")
            result[name] = run_group(model, device, path, seed, replicas, length, 4096, 4)
            checks[name] = feedback(model, device, path, replicas, 4096, 4)
            if checks[name]["changed"]:
                raise ValueError(f"greedy feedback mismatch: {checks[name]}")
            hashes[name] = sha(path)
    record = dict(task="dialogue", train=meta, checkpoint_sha256=sha(checkpoint), result=result,
                  feedback=checks, raw_sha256=hashes, seconds=time.monotonic()-start,
                  peak_bytes=torch.cuda.max_memory_allocated())
    save(out/"summary.json", record)
    print("late GET", result["free"]["windows"]["32768-65536"], "held", result["stress"]["correct"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for dialogue validation")
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate(args.run)
