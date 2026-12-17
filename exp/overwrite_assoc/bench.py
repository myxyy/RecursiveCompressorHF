"""FP32, single-device, fixed workloads for the overwrite alternatives."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from exp.ablate_logkv.bench import bytes_cached
from exp.multihead_assoc.evaluate import store
from exp.standalone_assoc import bytes_data

from . import factory


@torch.inference_mode()
def run(root, dest):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    _, valid, _ = bytes_data.load()
    x = valid[valid[:, 2048] >= 0][:16, :2048].cuda()
    assert x.shape == (16, 2048)
    models = {m: factory.load(root, "bytes", m, 0).cuda() for m in factory.PAIRED}
    out = {m: {"tokens_s": [], "ms_per_step": [], "bytes_per_sequence": []} for m in models}
    order = list(models)
    for trial in range(13):
        for name in order:
            model = models[name]
            state = None
            torch.cuda.synchronize()
            start = perf_counter()
            for block in x.split(256, 1):
                _, state = model.step(block, state)
                if not trial:
                    out[name]["bytes_per_sequence"].append(bytes_cached(state) // len(x))
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            _, state = model.step(x[:, :1024])
            torch.cuda.synchronize()
            start = perf_counter()
            for token in x[:, 1024:1088].unbind(1):
                _, state = model.predict(token, state)
            torch.cuda.synchronize()
            ms = 1000 * (perf_counter() - start) / 64
            if trial:
                out[name]["tokens_s"].append(x.numel() / elapsed)
                out[name]["ms_per_step"].append(ms)
        order = order[1:] + order[:1]
    for name, row in out.items():
        assert set(row["bytes_per_sequence"]) == {4256 * models[name].depth}
        row["median_tokens_s"] = median(row["tokens_s"])
        row["median_ms"] = median(row["ms_per_step"])
        print(name, row["median_tokens_s"], row["median_ms"], flush=True)
    dest.mkdir(exist_ok=True, parents=True)
    store(
        dest / "bench.json",
        {
            "task": "bytes",
            "seed": 0,
            "batch": 16,
            "length": 2048,
            "chunk": 256,
            "prefix": 1024,
            "steps": 64,
            "precision": "FP32",
            "device": torch.cuda.get_device_name(),
            "models": out,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    run(**vars(p.parse_args()))
