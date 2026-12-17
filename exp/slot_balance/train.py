"""Paired training for the collision study. Each run is a fresh single-task fit."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from exp.streaming import tasks
from exp.trace_logkv.train import batches, initialize, save, TraceConfig
from models.slot_balance import BalancedConfig, BalancedLogKV

# (MI coefficient, effective slot target or 0 for uncapped MI, threshold, orthogonal init)
VARIANTS = {
    "base": (0., 0, 0., False),
    "mi": (.01, 0, 0., False),
    "cut": (0., 0, .1, False),
    "orth": (0., 0, 0., True),
    "mi-cut": (.01, 0, .1, False),
    "mi-orth": (.01, 0, 0., True),
    "cut-orth": (0., 0, .1, True),
    "all": (.01, 0, .1, True),
    "floor": (.01, 8, 0., False),
    "floor-all": (.01, 8, .1, True),
    "mild": (.01, 0, 0., False),
}
STEPS = 1600


def make(variant, seed, task="dialogue"):
    torch.manual_seed(seed)
    vocab = tasks.VOCAB if task == "dialogue" else 10
    base, _ = initialize(TraceConfig(vocab_size=vocab, window=0))
    coefficient, floor, threshold, orth = VARIANTS[variant]
    config = BalancedConfig(vocab, coefficient=coefficient, floor=floor,
                            threshold=threshold, orthogonal=orth, sharp_weight=.25 if variant == "mild" else 1.)
    model = BalancedLogKV(config, backbone=base)
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if name != "addr":
            digest.update(name.encode())
            digest.update(p.detach().numpy().tobytes())
    return model, digest.hexdigest()


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = BalancedLogKV(BalancedConfig(**obj["meta"]["config"]))
    model.load_state_dict(obj["model"], strict=True)
    return model.eval(), obj["meta"]


def train(variant, seed, run, task="dialogue"):
    run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model, initial = make(variant, seed, task)
    for layer in model.layers:
        layer.attention.recompute_attention = False
    meta = dict(task=task, variant=variant, seed=seed, config=asdict(model.config),
                steps=STEPS, shared_init=initial, torch=str(torch.__version__),
                address_init=hashlib.sha256(model.addr.detach().numpy().tobytes()).hexdigest(),
                gpu=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in model.parameters()))
    save(run / "config.json", meta)
    print(meta, flush=True)
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=True)
    stream = batches("dialogue" if task == "dialogue" else "selective-copying", seed)
    digest = hashlib.sha256()
    total = longest = count = correct = 0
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
                    count += y.size(0)*10
                    correct += int(result.logits[:, -10:].argmax(-1).eq(y[:, -10:]).sum())
            if i % 100 == 0 or i == 1:
                stat = dict(step=i, lr=rate, loss=result.loss.item(), ce=result.ce.item(),
                            aux=None if result.aux is None else result.aux.item(), grad_norm=float(norm),
                            correct=correct, count=count, accuracy=correct/max(count, 1),
                            data_sha256=digest.hexdigest(), tokens=total, max_len=longest,
                            seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated())
                print(json.dumps(stat, allow_nan=False), file=log)
                print(i, stat["accuracy"], stat["aux"], stat["seconds"], flush=True)
                count = correct = 0
    torch.save(dict(meta=meta, model=model.state_dict(), last=stat), run / "final.tmp")
    (run / "final.tmp").rename(run / "final.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("seed", type=int)
    p.add_argument("run", type=Path)
    p.add_argument("--task", choices=("dialogue", "selective"), default="dialogue")
    train(**vars(p.parse_args()))
