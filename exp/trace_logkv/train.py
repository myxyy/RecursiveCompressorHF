"""Independent scratch training with the repository's original online tasks."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from exp.copying import task as copying
from exp.selective_copying import task as selective
from exp.streaming import tasks
from models.trace_logkv import TraceConfig, TraceLogKV

COPY = {module.TASK_NAME: module for module in (copying, selective)}
TASKS = (*COPY, 'dialogue')
ALL_TASKS = (*TASKS, "pcfg")
CALIBRATION = 64


def schedule_for(task):
    if task == "joint":
        return TASKS
    if task == "joint4":
        return ALL_TASKS
    return (task,)


def initialize(config):
    """Match all shared initial tensors to the original seed, even with parameters removed."""
    full = TraceLogKV(config if config.window else replace(config, window=16))
    if config.window:
        model = full
    else:
        model = TraceLogKV(config)
        initial = full.state_dict()
        model.load_state_dict({k: initial[k] for k in model.state_dict()})
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if not name.startswith(("reader.lags.", "reader.ordered_value.")):
            digest.update(name.encode())
            digest.update(p.detach().numpy().tobytes())
    return model, digest.hexdigest()


def batches(task, seed):
    if task in ("dialogue", "pcfg"):
        rng, lengths = random.Random(10000 + seed), random.Random(20000 + seed)
        while True:
            n = lengths.choice((256, 512, 1024, 2048))
            yield tasks.batch(task, n, 16, rng)
    else:
        g = torch.Generator().manual_seed(seed + 1)
        while True:
            u = torch.rand(1, generator=g).item()
            t = max(1, min(2028, int(math.exp(u * math.log(2029)))))
            yield COPY[task].make_batch(t, 64, generator=g)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def train(task, seed, steps, out, lr=0.002, width=96, no_order=False):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    schedule = schedule_for(task)
    cfg = TraceConfig(COPY[task].VOCAB_SIZE if task in COPY else tasks.VOCAB, d_model=width,
                      window=0 if no_order else 16)
    model, initial_hash = initialize(cfg)
    # A read-only first pass over training inputs. Replay these very batches
    # below so that the fit has no access to additional data.
    counts = None
    warm = 0
    if cfg.window:
        counts = torch.zeros(cfg.vocab_size, dtype=torch.long)
        warm = min(CALIBRATION * len(schedule), steps)
        data = {k: batches(k, seed) for k in schedule}
        for i in range(warm):
            x, _ = next(data[schedule[i % len(schedule)]])
            counts += torch.bincount(x.flatten(), minlength=cfg.vocab_size)
        model.fit_clock(counts)
    meta = dict(task=task, seed=seed, steps=steps, width=width, lr=lr, config=asdict(cfg),
                parameters=sum(p.numel() for p in model.parameters()), shared_init_sha256=initial_hash,
                counts=counts.tolist() if cfg.window else None, calibration_batches=warm,
                inactive=(~model.reader.active).nonzero().flatten().tolist() if cfg.window else None,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    save(out / "config.json", meta)
    print(meta, flush=True)
    for layer in model.layers:
        layer.attention.recompute_attention = False
    model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    stream = {k: batches(k, seed) for k in schedule}
    digest = hashlib.sha256()
    start = time.monotonic()
    tokens, max_len = 0, 0
    totals = {k: [0, 0] for k in schedule}
    with (out / "train.jsonl").open("x", buffering=1) as log:
        for step in range(1, steps + 1):
            name = schedule[(step - 1) % len(schedule)]
            x, y = next(stream[name])
            tokens += x.numel()
            max_len = max(max_len, x.shape[1])
            digest.update(x.numpy().tobytes())
            digest.update(y.numpy().tobytes())
            x, y = x.cuda(), y.cuda()
            progress = max(step - 80, 0) / max(1, steps - 80)
            rate = lr * min(step / 80, 1.) * (.55 + .45 * math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x, labels=y)
            result.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                if name == "dialogue":
                    mask = (y >= tasks.VALUES[0]) & (y <= tasks.VALUES[-1])
                    n = int(((result.logits.argmax(-1) == y) & mask).sum())
                    size = int(mask.sum())
                elif name == "pcfg":
                    n = int((result.logits.argmax(-1) == y).sum())
                    size = y.numel()
                else:
                    _, n, _, size = COPY[name].score_logits(result.logits, y)
                totals[name][0] += n
                totals[name][1] += size
            if step % 50 == 0 or step == steps:
                rec = dict(step=step, lr=rate, last_loss=float(result.loss), grad_norm=float(norm),
                           seconds=time.monotonic()-start, tokens=tokens, max_len=max_len,
                           train={k: dict(correct=a, count=b, acc=a/max(1,b)) for k,(a,b) in totals.items()},
                           peak_bytes=torch.cuda.max_memory_allocated(), data_sha256=digest.hexdigest())
                print(json.dumps(rec), file=log)
                print(json.dumps(rec), flush=True)
                totals = {k: [0, 0] for k in schedule}
    torch.save(dict(meta=meta, model=model.state_dict(), last=rec), out / "final.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=[*ALL_TASKS, "joint", "joint4"])
    parser.add_argument("--no-order", action="store_true", help="Remove ordered memory and clock calibration")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--width", type=int, default=96)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
