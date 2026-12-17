"""Paired training for learned phase addressing. Each run is a fresh single-task fit."""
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
from exp.slot_balance.train import make as mild_make, load as mild_load

STEPS = 1600
STREAMS = dict(copying="copying", selective="selective-copying", dialogue="dialogue", pcfg="pcfg")


def make(variant, seed, task):
    if variant == "mild":
        return mild_make("mild", seed, "dialogue" if task == "pcfg" else task)
    from models.phase_logkv import PhaseLogKV, configuration
    torch.manual_seed(seed)
    vocab = tasks.VOCAB if task in ("dialogue", "pcfg") else 10
    base, _ = initialize(TraceConfig(vocab_size=vocab, window=0))
    model = PhaseLogKV(configuration(variant, vocab), backbone=base)
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if name != "addr" and not name.startswith("phase"):
            digest.update(name.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
    return model, digest.hexdigest()


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["meta"]["variant"] == "mild":
        return mild_load(path)
    from models.phase_logkv import PhaseConfig, PhaseLogKV
    model = PhaseLogKV(PhaseConfig(**obj["meta"]["config"]))
    model.load_state_dict(obj["model"], strict=True)
    return model.eval(), obj["meta"]


def training_batches(task, seed, schedule):
    if schedule == "standard":
        yield from batches(STREAMS[task], seed)
        return
    if schedule != "ramp" or task not in ("copying", "selective"):
        raise ValueError("ramp requires a copying task")
    from exp.variable_memory.task import make_batch
    g = torch.Generator().manual_seed(100001 + seed)
    main = batches(STREAMS[task], seed)
    # Replace, rather than prepend, 400 batches. Batches 401-1600 are paired.
    for i in range(400):
        next(main)
        ceiling = (3, 4, 6, 10)[i // 100]
        length = (8, 16, 32, 128)[i // 100]
        m = int(torch.randint(2, ceiling+1, (1,), generator=g))
        t = int(torch.randint(1, length+1, (1,), generator=g))
        yield make_batch(STREAMS[task], m, t, 0, 64, g)
    yield from main


def train(variant, seed, run, task="dialogue", schedule="standard"):
    if variant in ("active", "read", "margin"):
        raise ValueError("Use exp.phase_logkv.intervene on a contextual run")
    run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model, initial = make(variant, seed, task)
    for layer in model.layers:
        layer.attention.recompute_attention = False
    meta = dict(task=task, schedule=schedule, variant=variant, seed=seed, config=asdict(model.config),
                steps=STEPS, shared_init=initial, torch=str(torch.__version__),
                address_init=hashlib.sha256(model.addr.detach().numpy().tobytes()).hexdigest(),
                gpu=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in model.parameters()))
    save(run / "config.json", meta)
    print(meta, flush=True)
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=True)
    stream = training_batches(task, seed, schedule)
    digest = hashlib.sha256()
    total = longest = count = correct = exact = 0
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
                elif task == "pcfg":
                    count += y.numel()
                    correct += int((result.logits.argmax(-1) == y).sum())
                else:
                    m = int(y[0].count_nonzero()) if schedule == "ramp" and i <= 400 else 10
                    count += y.size(0)*m
                    hit = result.logits[:, -m:].argmax(-1).eq(y[:, -m:])
                    correct += int(hit.sum())
                    exact += int(hit.all(1).sum())
            if i % 100 == 0 or i == 1:
                stat = dict(step=i, lr=rate, loss=result.loss.item(), ce=result.ce.item(),
                            aux=None if result.aux is None else result.aux.item(), grad_norm=float(norm),
                            correct=correct, count=count, exact=exact, accuracy=correct/max(count, 1),
                            data_sha256=digest.hexdigest(), tokens=total, max_len=longest,
                            seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated())
                print(json.dumps(stat, allow_nan=False), file=log)
                print(i, stat["accuracy"], exact, stat["aux"], stat["seconds"], flush=True)
                count = correct = exact = 0
    torch.save(dict(meta=meta, model=model.state_dict(), last=stat), run / "final.tmp")
    (run / "final.tmp").rename(run / "final.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("seed", type=int)
    p.add_argument("run", type=Path)
    p.add_argument("--task", choices=STREAMS, default="dialogue")
    p.add_argument("--schedule", choices=("standard", "ramp"), default="standard")
    train(**vars(p.parse_args()))
