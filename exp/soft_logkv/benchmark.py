"""Paired forward and backward timings with the same fixed batch on one GPU."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from exp.selective_copying import task
from .train import load, save


def trial(path, x, y):
    model, meta = load(path)
    model.cuda().train()
    for layer in model.layers:
        layer.attention.recompute_attention = False

    def step():
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, labels=y).loss
        loss.backward()

    for _ in range(4):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(15):
        start = perf_counter()
        step()
        torch.cuda.synchronize()
        samples.append((perf_counter()-start) * 1000)
    return dict(variant=meta["variant"], seed=meta["seed"], length=x.size(1), batch=len(x),
                device=torch.cuda.get_device_name(), ms=samples, median_ms=median(samples),
                peak_bytes=torch.cuda.max_memory_allocated())


def benchmark(root, report):
    variants = ("first", "token", "context", "top4", "dynamic", "both")
    x, y = task.make_batch(2028, 32, generator=torch.Generator().manual_seed(74204), device="cuda")
    results = []
    for seed, order in enumerate((variants, variants[::-1])):
        for variant in order:
            record = trial(root / f"selective-{variant}-{seed}/final.pt", x, y)
            results.append(record)
            print(variant, seed, record["median_ms"], record["peak_bytes"])
    save(report / "benchmark.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    benchmark(args.root, args.report)
