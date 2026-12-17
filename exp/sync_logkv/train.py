"""Adapt a single-request PhaseLogKV to streams of 2 to 4 requests."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import random
import time

import torch

from exp.phase_logkv.train import load as load_parent
from models.phase_logkv import PhaseConfig
from models.sync_logkv import SyncLogKV
from .task import make_series

BASE = Path("/mnt/raid0/RecursiveCompressor/experiments/phase-logkv-20261216")
ROOT = BASE.parent / "sync-logkv-20261216"
MODES = ("gate", "control", "joint", "event", "paused", "eventpause", "controlpause", "visible")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build(path, *, skip_idle=False, visible=False):
    parent, _ = load_parent(path)
    model = SyncLogKV(parent.config, skip_idle=skip_idle, visible=visible)
    state = dict(parent.state_dict(), transition=torch.zeros_like(model.transition))
    if visible:
        state["signal"] = torch.zeros_like(model.signal)
    model.load_state_dict(state)
    return model


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    model = SyncLogKV(PhaseConfig(**meta["config"]), skip_idle=meta.get("skip_idle", False),
                      visible=meta.get("visible", False))
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), saved["meta"]


def add_pauses(series, lengths, horizons, rng):
    """Insert blanks during some answers, retaining regular zero supervision on blanks."""
    x, y = series
    start, cursor = 0, 0
    inputs, targets = [], []
    for m, t in zip(lengths, horizons, strict=True):
        cursor += 2*m + t
        if m >= 2 and rng.random() < .5:
            pos = cursor - rng.randint(1, m-1)
            pause = x.new_zeros(len(x), rng.randint(1, 12))
            inputs.extend((x[:, start:pos], pause))
            targets.extend((y[:, start:pos], pause))
            start = pos
    return torch.cat([*inputs, x[:, start:]], 1), torch.cat([*targets, y[:, start:]], 1)


def batches(seed, batch, paused=False):
    rng = random.Random(617000 + seed)
    pause_rng = random.Random(917000 + seed)
    gen = torch.Generator().manual_seed(817000 + seed)
    for i in itertools.count(1):
        n = 2 if i <= 60 else rng.randint(2, 4)
        lengths = [rng.randint(4, 10) for _ in range(n)]
        horizons = [rng.randint(1, 32 if i <= 60 else 128) for _ in range(n)]
        series = make_series(lengths, horizons, batch, gen)
        yield add_pauses(series, lengths, horizons, pause_rng) if paused else series


def train(seed, mode, variant, steps, batch, root, parent_dir, gate_lr, lr):
    run = root / f"{variant}-{mode}-{seed}"
    run.mkdir(parents=True, exist_ok=False)
    parent = parent_dir / f"selective-{variant}-{seed}" / "final.pt"
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    events = mode in ("event", "eventpause", "visible")
    paused = mode in ("paused", "eventpause", "controlpause", "visible")
    model = build(parent, skip_idle=events, visible=mode == "visible").cuda()
    for layer in model.layers:
        layer.attention.recompute_attention = False
    params = [p for p in model.parameters() if p is not model.transition and p is not model.signal]
    for p in params:
        p.requires_grad_(mode != "gate")
    model.transition.requires_grad_(mode not in ("control", "controlpause"))
    metadata = dict(variant=variant, mode=mode, seed=seed, steps=steps, batch=batch, lr=lr,
                    gate_lr=gate_lr, parent=str(parent), parent_sha256=digest(parent),
                    config=asdict(model.config), torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(), trainable=sum(
                        p.numel() for p in model.parameters() if p.requires_grad))
    if events or paused:
        metadata.update(skip_idle=events, paused=paused)
    if model.signal is not None:
        metadata.update(visible=True, signal_lr=.03)
    (run / "config.json").write_text(json.dumps(metadata, indent=2))
    model.train()
    groups = [dict(params=[model.transition], lr=gate_lr, weight_decay=0.),
              dict(params=params, lr=lr, weight_decay=.01)]
    if model.signal is not None:
        groups.append(dict(params=[model.signal], lr=metadata["signal_lr"], weight_decay=0.))
    opt = torch.optim.AdamW(groups, fused=True)
    stream = batches(seed, batch, paused)
    stream_hash = sha256()
    start = time.perf_counter()
    tokens = longest = total = hits = 0
    with (run / "train.jsonl").open("x", buffering=1) as log:
        for i in range(1, steps + 1):
            x, y = next(stream)
            tokens += x.numel()
            longest = max(longest, x.size(1))
            for t in x, y:
                stream_hash.update(t.numpy().tobytes())
            x, y = x.cuda(), y.cuda()
            decay = .55 + .45 * math.cos(math.pi * (i-1) / steps)
            for group, rate in zip(opt.param_groups, (gate_lr, lr, metadata.get("signal_lr"))):
                group["lr"] = rate * decay
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x, labels=y)
            result.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                # Project after each update. Entries at either endpoint can still train.
                model.transition.clamp_(0., 1.)
                hits += int(((result.logits.argmax(-1) == y) & y.ne(0)).sum())
                total += int(y.ne(0).sum())
                if i == 1 or i % 20 == 0 or i == steps:
                    row = dict(step=i, ce=float(result.ce), loss=float(result.loss), grad=float(norm),
                               digits=total, correct=hits, transition=model.transition.tolist(),
                               tokens=tokens, max_length=longest, data_sha256=stream_hash.hexdigest(),
                               seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated())
                    print(json.dumps(row, allow_nan=False), file=log)
                    print(run.name, i, round(hits/total, 5), [round(f, 4) for f in
                          model.transition.flatten().tolist()], round(row["seconds"], 1), flush=True)
                    hits = total = 0
    torch.save(dict(meta=metadata, model=model.state_dict(), last=row), run / "final.tmp")
    (run / "final.tmp").rename(run / "final.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("seed", type=int)
    p.add_argument("--variant", choices=("contextual", "margin"), default="margin")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--parent-dir", type=Path, default=BASE)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--gate-lr", type=float, default=.05)
    p.add_argument("--lr", type=float, default=.0003)
    train(**vars(p.parse_args()))
