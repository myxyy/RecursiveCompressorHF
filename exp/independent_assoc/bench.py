"""Interleave matched models on one GPU after the training and evaluation jobs exit."""
import argparse
from pathlib import Path
from statistics import median
import time

import torch

from exp.ablate_logkv.bench import SHORT, bytes_cached
from exp.multihead_assoc import factory as shared
from exp.multihead_assoc.evaluate import store
from . import factory


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    x = SHORT["turns"].examples()[0][:16].cuda()
    models = {}
    for mode in factory.MODES:
        models["shared_"+mode] = shared.load(shared.ROOT, "selective", mode, 0, "sync").cuda()
        models["independent_"+mode] = factory.load(root, "selective", mode, 0, "sync").cuda()
    order = list(models)
    rows = {k:dict(tokens_s=[], ms_per_step=[], bytes_per_sequence=[], assoc_bytes=[]) for k in order}
    # Warm up once. Rotate order for two full cycles of measured trials.
    for trial in range(1 + 2 * len(order)):
        for key in order:
            model, row = models[key], rows[key]
            state = None
            torch.cuda.synchronize()
            start = time.perf_counter()
            for block in x.split(1024, 1):
                _, state = model.step(block, state)
                if not trial:
                    row["bytes_per_sequence"].append(bytes_cached(state)//len(x))
                    row["assoc_bytes"].append(bytes_cached(state[1])//len(x))
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            _, state = model.step(x[:, :4096])
            torch.cuda.synchronize()
            start = time.perf_counter()
            for current in x[:, 4096:4160].unbind(1):
                _, state = model.predict(current, state)
            torch.cuda.synchronize()
            latency = 1000 * (time.perf_counter() - start)/64
            if trial:
                row["ms_per_step"].append(latency)
                row["tokens_s"].append(x.numel()/elapsed)
        order = order[1:] + order[:1]
    for key, row in rows.items():
        row.update(median_tokens_s=median(row["tokens_s"]), median_ms=median(row["ms_per_step"]))
        clocks = int(key[-1]) if key.startswith("independent") else 1
        assert set(row["assoc_bytes"]) == {4*(32*32+32+4*clocks)}
        print(key, row["median_tokens_s"], row["median_ms"], row["assoc_bytes"][-1])
    store(root / "bench.json", dict(batch=len(x), length=x.size(1), seed=0, prefix=4096,
                                    steps=64, chunk=1024, device=torch.cuda.get_device_name(),
                                    precision="FP32", rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    run(**vars(p.parse_args()))
