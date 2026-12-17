"""Matched FP32 streaming cost on the same GPU, excluding data transfer."""
import argparse
from pathlib import Path
import json
import statistics
import time

import torch
from torch.utils._pytree import tree_flatten

from .evaluate import get_model, SHORT
from .train import ROOT


def bytes_cached(state):
    items = tree_flatten(state)[0]
    # Report logical, not allocator or storage size.
    return sum(x.numel()*x.element_size() for x in items if torch.is_tensor(x))


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    tokens = SHORT["turns"].examples()[0][:16].cuda()
    rows = {}
    for mode in ("full", "local", "point", "ffn", "bare"):
        model, _ = get_model(root, mode, 0, mode != "full")
        model.cuda()
        state_counts = []
        state = None
        for block in tokens.split(1024, 1):
            _, state = model.step(block, state)
            state_counts.append(bytes_cached(state))
        times = []
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            state = None
            for block in tokens.split(1024, 1):
                _, state = model.step(block, state)
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
        # Measure end-to-end repeated predict, with each trial starting
        # from the same 4096-token state. No argmax or CPU copy.
        _, cache = model.step(tokens[:, :4096])
        samples = []
        for trial in range(6):
            torch.cuda.synchronize()
            start = time.perf_counter()
            state = cache
            for x in tokens[:, 4096:4224].unbind(1):
                _, state = model.predict(x, state)
            torch.cuda.synchronize()
            if trial:
                samples.append(1000*(time.perf_counter()-start)/128)
        rows[mode] = dict(stream_seconds=times, stream_tokens_s=tokens.numel()/statistics.median(times),
                          step_ms=samples, median_step_ms=statistics.median(samples),
                          state_bytes_batch=state_counts, parameters=sum(p.numel() for p in model.parameters()))
        print(mode, round(rows[mode]["stream_tokens_s"]), round(rows[mode]["median_step_ms"], 3),
              state_counts, flush=True)
        del model
    report = dict(device=torch.cuda.get_device_name(), precision="FP32", seed=0, batch=len(tokens),
                  length=tokens.size(1), chunk=1024, prefix=4096, steps=128, rows=rows)
    with (root/"bench.json").open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    run(**vars(p.parse_args()))
