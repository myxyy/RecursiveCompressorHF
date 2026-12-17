"""Depth study, paired to the independent four-head inputs and optimizer."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from exp.independent_assoc import factory as prior
from exp.multihead_assoc.train import batches, rates
from exp.streaming import tasks
from exp.sync_logkv.train import digest
from .factory import MODES, ROOT, make, to_sync


def reference(task, seed, stage):
    if stage not in ("phase", "sync") or (stage == "sync" and task != "selective"):
        raise ValueError((task, stage))
    return prior.path(prior.ROOT, task, "h4", seed, stage).parent


def optimizer(model, sync):
    if not sync:
        return torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=True)
    transitions = [b.memory.transition for b in model.blocks]
    signals = [b.memory.signal for b in model.blocks]
    special = {id(p) for p in transitions + signals}
    others = [p for p in model.parameters() if id(p) not in special]
    return torch.optim.AdamW([dict(params=transitions, weight_decay=0.),
                              dict(params=others, weight_decay=.01),
                              dict(params=signals, weight_decay=0.)], fused=True)


def batch_limit(task, stage, mode, x, micro_batch=None):
    if micro_batch is not None and micro_batch < 1:
        raise ValueError("micro_batch must be positive")
    rows = min(len(x), micro_batch or len(x))
    if task == "selective" and stage == "phase":
        # Limit the product of batch, time and depth even below 1024 tokens.
        cap = 65536 // (int(mode[1:]) * x.size(1))
        if cap < 1:
            raise ValueError("A single example exceeds the layer-token budget")
        if micro_batch is None and x.size(1) >= 1024:
            rows = {"d1": 32, "d2": 16, "d4": 8, "d8": 4}[mode]
        return min(rows, cap, len(x))
    return rows


def accumulate(model, task, x, y, limit, device="cuda"):
    """Split only rows. CE averages over labeled positions, auxiliary over rows."""
    valid = int(y.ne(-100).sum()) if limit < len(y) else None
    if valid == 0:
        raise ValueError("No supervised positions in the batch")
    loss = ce = count = correct = 0
    for inputs, labels in zip(x.split(limit), y.split(limit), strict=True):
        fraction = len(inputs)/len(x)
        weight = int(labels.ne(-100).sum())/valid if valid is not None else 1.
        inputs, labels = inputs.to(device), labels.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=inputs.is_cuda):
            result = model(inputs, labels=labels)
            scaled = result.loss if fraction == 1. else result.loss * fraction
            if weight != fraction:
                scaled = scaled + (weight - fraction) * result.ce
        scaled.backward()
        with torch.no_grad():
            loss += scaled.detach()
            ce += result.ce.detach() * weight
            if task == "dialogue":
                mask = (labels >= tasks.VALUES[0]) & (labels <= tasks.VALUES[-1])
            else:
                mask = labels > 0 if task == "selective" else labels >= 0
            count += mask.sum()
            correct += ((result.logits.argmax(-1) == labels) & mask).sum()
        del result, scaled
    return loss, ce, int(count), int(correct)


def train(root, task, mode, seed, stage="phase", micro_batch=None):
    if mode not in MODES or (micro_batch is not None and micro_batch < 1):
        raise ValueError((mode, micro_batch))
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
        initial = digest(path)
    else:
        model, initial = make(task, mode, seed)
    addresses = [sha256(b.memory.addr.detach().numpy().tobytes()).hexdigest() for b in model.blocks]
    meta = dict(mode=mode, task=task, seed=seed, stage=stage, steps=steps, init=initial,
                address_init=addresses, reference=str(parent), config=asdict(model.config),
                depth=len(model.blocks), micro_batch=micro_batch,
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
    tokens = total = correct = split_steps = 0
    with (run / "train.jsonl").open("x", buffering=1) as log:
        for i in range(1, steps + 1):
            x, y = next(data)
            tokens += x.numel()
            for t in x, y:
                stream_hash.update(t.numpy().tobytes())
            if task == "bytes":
                labels_hash.update(y.numpy().tobytes())
            for group, rate in zip(opt.param_groups, rates(i, steps, sync), strict=True):
                group["lr"] = rate
            opt.zero_grad(set_to_none=True)
            limit = batch_limit(task, stage, mode, x, micro_batch)
            split_steps += int(limit < len(x))
            loss, ce, count, hits = accumulate(model, task, x, y, limit)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                if sync:
                    for block in model.blocks:
                        block.memory.transition.clamp_(0., 1.)
                total += count
                correct += hits
                if i not in ref:
                    continue
                expected = ref.pop(i)
                row = dict(step=i, ce=float(ce), loss=float(loss), grad=float(grad),
                           count=total, correct=correct, tokens=tokens, data_sha256=stream_hash.hexdigest(),
                           split_steps=split_steps, seconds=time.perf_counter()-start,
                           peak=torch.cuda.max_memory_allocated())
                if task == "bytes":
                    row["labels_sha256"] = labels_hash.hexdigest()
                if sync:
                    row["transition"] = [b.memory.transition.tolist() for b in model.blocks]
                if any(row[k] != expected[k] for k in ("tokens", "count", "data_sha256", "labels_sha256")
                       if k in expected):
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
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("phase", "sync", "both"))
    parser.add_argument("--micro-batch", type=int, help="Override the row limit within the selective phase token budget")
    args = parser.parse_args()
    stage = args.stage or ("both" if args.task == "selective" else "phase")
    if stage != "phase" and args.task != "selective":
        parser.error("Only selective copying has a sync stage")
    # A second worker can have completed a queued run already. A directory
    # alone never counts as completion and incomplete runs are never overwritten.
    final = args.root / f"{args.task}-{args.mode}-{args.seed}" / (
        "phase" if stage == "phase" else "sync") / "final.pt"
    if final.is_file() and (args.task != "selective" or stage != "phase"):
        from .audit import training
        evidence = training(args.root, args.task, args.mode, args.seed)
        if any(r["micro_batch"] != args.micro_batch for r in evidence.values()):
            raise ValueError("Existing run used a different micro-batch policy")
        print("Verified completed run", final, flush=True)
        raise SystemExit(0)
    for part in (("phase", "sync") if stage == "both" else (stage,)):
        train(args.root, args.task, args.mode, args.seed, part, args.micro_batch)
