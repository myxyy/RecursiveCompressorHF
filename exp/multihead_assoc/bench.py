"""Matched full-model latency and retained state in FP32, one GPU at a time."""
import argparse
from pathlib import Path
import statistics
import time

import torch

from exp.ablate_logkv.bench import bytes_cached, SHORT
from . import factory
from .evaluate import store


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    x = SHORT["turns"].examples()[0][:16].cuda()
    models = {k: factory.load(root, "selective", k, 0, "sync").cuda() for k in factory.MODES}
    rows = {k: dict(stream_tokens_s=[], ms_per_step=[], bytes_per_sequence=[],
                    assoc_bytes_per_sequence=[]) for k in models}
    for trial in range(7):
        # Rotate order to limit bias from the first model and GPU power state.
        for k in factory.MODES[trial % 3:] + factory.MODES[:trial % 3]:
            model = models[k]
            row = rows[k]
            state = None
            torch.cuda.synchronize()
            start = time.perf_counter()
            for block in x.split(1024, 1):
                _, state = model.step(block, state)
                if not trial:
                    row["bytes_per_sequence"].append(bytes_cached(state)//len(x))
                    row["assoc_bytes_per_sequence"].append(bytes_cached(state[1])//len(x))
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            _, state = model.step(x[:, :4096])
            torch.cuda.synchronize()
            start = time.perf_counter()
            for current in x[:, 4096:4160].unbind(1):
                _, state = model.predict(current, state)
            torch.cuda.synchronize()
            if trial:
                row["ms_per_step"].append(1000*(time.perf_counter()-start)/64)
                row["stream_tokens_s"].append(x.numel()/elapsed)
    for k, row in rows.items():
        row.update(median_tokens_s=statistics.median(row["stream_tokens_s"]),
                   median_ms=statistics.median(row["ms_per_step"]))
        print(k, row["median_tokens_s"], row["median_ms"], row["bytes_per_sequence"][-1])
        assert row["assoc_bytes_per_sequence"] == rows["h1"]["assoc_bytes_per_sequence"]
        assert row["bytes_per_sequence"] == rows["h1"]["bytes_per_sequence"]
    store(root/"bench.json", dict(batch=len(x), length=x.size(1), seed=0, prefix=4096,
                                   steps=64, chunk=1024, device=torch.cuda.get_device_name(),
                                   precision="FP32", rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    run(**vars(p.parse_args()))
