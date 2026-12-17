"""Paired scratch training of soft memory ablations on one task at a time."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from exp.selective_copying import task as selective
from exp.streaming import tasks
from exp.trace_logkv.train import batches, initialize, save, TraceConfig
from models.soft_logkv import SoftConfig, SoftLogKV

VARIANTS = {
    "first": ("first", 0, False),
    "token": ("token", 0, False),
    "context": ("context", 0, False),
    "top4": ("context", 4, False),
    "dynamic": ("context", 0, True),
    "both": ("context", 4, True),
    "lag": ("context", 0, False),
    "tied": ("context", 0, False),
    "tied4": ("context", 4, False),
    "tied4dyn": ("context", 4, True),
}
PAIRED = ("lag", "tied", "tied4", "tied4dyn")
TASKS = ("dialogue", "selective")
STEPS = 1600


def make(task, variant, seed, pilot_residual=False):
    torch.manual_seed(seed)
    vocab = tasks.VOCAB if task == "dialogue" else selective.VOCAB_SIZE
    # Reproduce the pilot initialization. Only the embedding, LogKV, norm
    # and output modules of this fresh backbone are used in SoftLogKV.
    base, _ = initialize(TraceConfig(vocab_size=vocab, window=0))
    config = SoftConfig(vocab, *VARIANTS[variant], previous=variant in PAIRED,
                        tied=variant in ("tied", "tied4", "tied4dyn"), pilot_residual=pilot_residual)
    model = SoftLogKV(config, backbone=base)
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if not name.startswith("key."):
            digest.update(name.encode())
            digest.update(p.detach().numpy().tobytes())
    return model, digest.hexdigest()


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = SoftLogKV(SoftConfig(**obj["meta"]["config"]))
    model.load_state_dict(obj["model"], strict=True)
    return model.eval(), obj["meta"]


def train(task, variant, seed, run, pilot_residual=False):
    run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model, initial = make(task, variant, seed, pilot_residual)
    for layer in model.layers:
        layer.attention.recompute_attention = False
    meta = dict(task=task, variant=variant, seed=seed, config=asdict(model.config),
                steps=STEPS, shared_init=initial, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in model.parameters()))
    save(run / "config.json", meta)
    print(meta, flush=True)
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=True)
    stream = batches("dialogue" if task == "dialogue" else selective.TASK_NAME, seed)
    digest = hashlib.sha256()
    total, longest, count, correct, digits = 0, 0, 0, 0, 0
    start = time.perf_counter()
    with (run / "train.jsonl").open("x", buffering=1) as log:
        for i in range(1, STEPS + 1):
            x, y = next(stream)
            total += x.numel()
            longest = max(longest, x.shape[1])
            for t in (x, y):
                digest.update(t.numpy().tobytes())
            x, y = x.cuda(), y.cuda()
            progress = max(0, i-80)/(STEPS-80)
            rate = .002 * min(i/80, 1.) * (.55 + .45*math.cos(math.pi*progress))
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x, labels=y)
            result.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                if task == "dialogue":
                    mask = (y >= tasks.VALUES[0]) & (y <= tasks.VALUES[-1])
                    count += int(mask.sum())
                    correct += int(((result.logits.argmax(-1) == y) & mask).sum())
                else:
                    d, e, _, n = selective.score_logits(result.logits, y)
                    count += n
                    correct += e
                    digits += d
            if i % 100 == 0 or i == 1:
                stat = dict(step=i, lr=rate, loss=float(result.loss.detach()), grad_norm=float(norm),
                            correct=correct, count=count, accuracy=correct/max(count, 1),
                            digit_rate=digits/(10*count) if task == "selective" else None,
                            data_sha256=digest.hexdigest(), tokens=total, max_len=longest,
                            seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated())
                print(json.dumps(stat, allow_nan=False), file=log)
                print(i, stat["accuracy"], stat["digit_rate"], stat["seconds"], flush=True)
                count = correct = digits = 0
    torch.save(dict(meta=meta, model=model.state_dict(), last=stat), run / "final.tmp")
    (run / "final.tmp").rename(run / "final.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("seed", type=int)
    p.add_argument("run", type=Path)
    p.add_argument("--pilot-residual", action="store_true")
    train(**vars(p.parse_args()))
