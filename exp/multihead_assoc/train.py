"""Train paired memory heads against the original full-model training streams."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch

from exp.ablate_logkv import train as old
from exp.standalone_assoc import train as single
from exp.streaming import tasks

ROOT = old.ROOT.parent / "multihead-assoc-20261217"


def reference(task, seed, stage):
    if stage == "sync":
        if task != "selective":
            raise ValueError("Only selective copying has a sync stage")
        return old.adapt.ROOT / f"margin-visible-{seed}"
    if stage != "phase":
        raise ValueError(stage)
    if task == "bytes":
        return single.ROOT / f"bytes-full-{seed}" / "phase"
    return old.adapt.BASE / f"{task}-contextual-{seed}"


def batches(task, seed, stage, info):
    if stage == "sync":
        return old.adapt.batches(seed, 32, True)
    if task == "bytes":
        from exp.standalone_assoc import bytes_data
        pool, _, meta = bytes_data.load()
        if meta != info["data"]:
            raise ValueError("MiniPile split or sample pool changed")
        return single.byte_batches(pool, seed)
    # All caches are optional. Uncached batches come from the same generator.
    cache = single.ROOT / "hold" if task == "dialogue" and seed >= 2 else old.ROOT
    return single.synthetic(cache, task, seed)


def optimizer(model, sync):
    if not sync:
        return torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=True)
    params = [p for p in model.parameters() if p is not model.transition and p is not model.signal]
    return torch.optim.AdamW([dict(params=[model.transition], weight_decay=0.),
                              dict(params=params, weight_decay=.01),
                              dict(params=[model.signal], weight_decay=0.)], fused=True)


def rates(i, steps, sync):
    if sync:
        decay = .55 + .45*math.cos(math.pi*(i-1)/steps)
        return [.05*decay, .0003*decay, .03*decay]
    progress = max(0, i-80)/(steps-80)
    return [.002 * min(i/80, 1.) * (.55 + .45*math.cos(math.pi*progress))]


def train(root, task, mode, seed, stage="phase"):
    from .factory import MODES, make, to_sync
    if mode not in MODES[1:]:
        raise ValueError("h1 is a read-only historical baseline. Train h2 or h4.")
    run = root / f"{task}-{mode}-{seed}" / stage
    parent = reference(task, seed, stage)
    info = json.loads((parent / "config.json").read_text())
    ref = {r["step"]: r for r in map(json.loads, (parent / "train.jsonl").read_text().splitlines())}
    sync = stage == "sync"
    steps = info["steps"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest" if sync else "high")
    if sync:
        path = run.parent / "phase" / "final.pt"
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if any(obj["meta"][k] != v for k, v in dict(mode=mode, task=task, seed=seed, stage="phase").items()):
            raise ValueError("Unexpected phase checkpoint")
        model = to_sync(mode, obj["model"])
        initial = old.adapt.digest(path)
    else:
        model, initial = make(task, mode, seed)
        if initial != info.get("shared_init", info.get("init")):
            raise ValueError("Initialization differs from the paired reference")
    for layer in model.layers:
        layer.attention.recompute_attention = False
    address_init = sha256(model.addr.detach().numpy().tobytes()).hexdigest()
    if not sync and address_init != info["address_init"]:
        raise ValueError("Slot initialization differs from the paired reference")
    meta = dict(mode=mode, task=task, seed=seed, stage=stage, steps=steps, init=initial,
                address_init=address_init, reference=str(parent), config=asdict(model.config),
                parameters=sum(p.numel() for p in model.parameters()),
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    if task == "bytes":
        meta["data"] = info["data"]
    data = batches(task, seed, stage, info)
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.json").write_text(json.dumps(meta, indent=2))
    model.cuda().train()
    opt = optimizer(model, sync)
    stream_hash, labels_hash = sha256(), sha256()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tokens = total = correct = 0
    with (run / "train.jsonl").open("x", buffering=1) as log:
        for i in range(1, steps + 1):
            x, y = next(data)
            tokens += x.numel()
            for t in x, y:
                stream_hash.update(t.numpy().tobytes())
            if task == "bytes":
                labels_hash.update(y.numpy().tobytes())
            x, y = x.cuda(), y.cuda()
            for group, rate in zip(opt.param_groups, rates(i, steps, sync), strict=True):
                group["lr"] = rate
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x, labels=y)
            result.loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                if sync:
                    model.transition.clamp_(0., 1.)
                if task == "dialogue":
                    mask = (y >= tasks.VALUES[0]) & (y <= tasks.VALUES[-1])
                else:
                    mask = y > 0 if task == "selective" else y >= 0
                total += int(mask.sum())
                correct += int(((result.logits.argmax(-1) == y) & mask).sum())
                if i not in ref:
                    continue
                expected = ref.pop(i)
                row = dict(step=i, ce=float(result.ce), loss=float(result.loss), grad=float(grad),
                           count=total, correct=correct, tokens=tokens, data_sha256=stream_hash.hexdigest(),
                           seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated())
                if task == "bytes":
                    row["labels_sha256"] = labels_hash.hexdigest()
                if sync:
                    row["transition"] = model.transition.tolist()
                if any(row[key] != expected[key] for key in ("tokens", "data_sha256", "labels_sha256")
                       if key in expected) or total != expected.get("digits", expected.get("count", total)):
                    raise ValueError(f"Training batch mismatch at {i}")
                print(json.dumps(row, allow_nan=False), file=log)
                print(run.parent.name, stage, i, round(correct/total, 5), round(row["ce"], 5),
                      round(row["seconds"], 1), flush=True)
                total = correct = 0
    if ref or row["step"] != steps:
        raise ValueError("Missing reference steps")
    torch.save(dict(meta=meta, model=model.state_dict(), last=row), run / "final.tmp")
    (run / "final.tmp").rename(run / "final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("task", choices=("selective", "dialogue", "pcfg", "bytes"))
    parser.add_argument("mode")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("phase", "sync", "both"))
    args = parser.parse_args()
    stage = args.stage or ("both" if args.task == "selective" else "phase")
    if stage != "phase" and args.task != "selective":
        parser.error("Only selective copying has a sync stage")
    for part in (("phase", "sync") if stage == "both" else (stage,)):
        train(args.root, args.task, args.mode, args.seed, part)
