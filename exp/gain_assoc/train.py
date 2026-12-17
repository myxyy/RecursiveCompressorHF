"""Train bounded motion gains on the original four-layer streams."""

import argparse
import json
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

from exp.overwrite_assoc import reuse
from exp.stacked_assoc.train import accumulate, batch_limit, batches, rates
from exp.sync_logkv.train import digest

from . import factory
from .factory import MODES, ROOT, make, to_sync


def optimizer(model, sync):
    # Preserve the established parameter groups. Gains have no weight decay:
    # a drift toward zero would be confounded with learned weakening of writes.
    gains = [p for k, p in model.named_parameters() if k.endswith("_gain")]
    transitions = [b.memory.transition for b in model.blocks] if sync else []
    signals = [b.memory.signal for b in model.blocks] if sync else []
    special = {id(p) for p in gains + transitions + signals}
    body = [p for p in model.parameters() if id(p) not in special]
    groups = [{"params": body, "weight_decay": 0.01}]
    if sync:
        groups = [
            {"params": transitions, "weight_decay": 0.0},
            *groups,
            {"params": signals, "weight_decay": 0.0},
        ]
    groups.append({"params": gains, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=0.002, fused=True)


def train(root, task, mode, seed, stage="phase"):
    if mode not in MODES or stage not in ("phase", "sync", "reuse"):
        raise ValueError((mode, stage))
    run = root / f"{task}-{mode}-{seed}" / stage
    if stage != "phase" and task != "selective":
        raise ValueError("Only copying uses sync/reuse")
    standard = "sync" if stage == "reuse" else stage
    parent = factory.previous.path(factory.previous.ROOT, task, "d4", seed, standard).parent
    info = json.loads((parent / "config.json").read_text())
    ref = {r["step"]: r for r in map(json.loads, (parent / "train.jsonl").read_text().splitlines())}
    sync = stage != "phase"
    steps = info["steps"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest" if sync else "high")
    if sync:
        path = factory.path(root, task, mode, seed, "phase")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if any(
            obj["meta"][k] != v
            for k, v in {
                "mode": mode,
                "task": task,
                "seed": seed,
                "stage": "phase",
            }.items()
        ):
            raise ValueError("Unexpected phase checkpoint")
        model = to_sync(mode, obj["model"])
        initial = digest(path)
    else:
        model, initial = make(task, mode, seed)
    addresses = [sha256(b.memory.addr.detach().numpy().tobytes()).hexdigest() for b in model.blocks]
    meta = {
        "mode": mode,
        "task": task,
        "seed": seed,
        "stage": stage,
        "steps": steps,
        "init": initial,
        "address_init": addresses,
        "reference": str(parent),
        "config": asdict(model.config),
        "depth": len(model.blocks),
        "micro_batch": None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
    }
    if task == "bytes":
        meta["data"] = info["data"]
    if stage == "reuse":
        data = reuse.batches(seed)
        for block in model.blocks:
            block.memory.aux_rows = 32
    else:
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
            schedule = rates(i, steps, sync)
            for group, rate in zip(opt.param_groups, [*schedule, schedule[int(sync)]], strict=True):
                group["lr"] = rate
            opt.zero_grad(set_to_none=True)
            limit = batch_limit(task, standard, "d4", x)
            split_steps += int(limit < len(x))
            loss, ce, count, hits = accumulate(model, task, x, y, limit)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            model.project_gains()
            with torch.no_grad():
                if sync:
                    for block in model.blocks:
                        block.memory.transition.clamp_(0.0, 1.0)
                total += count
                correct += hits
                if i not in ref:
                    continue
                expected = ref.pop(i)
                row = {
                    "step": i,
                    "gains": factory.gains(model),
                    "ce": float(ce),
                    "loss": float(loss),
                    "grad": float(grad),
                    "count": total,
                    "correct": correct,
                    "tokens": tokens,
                    "data_sha256": stream_hash.hexdigest(),
                    "split_steps": split_steps,
                    "seconds": time.perf_counter() - start,
                    "peak": torch.cuda.max_memory_allocated(),
                }
                if task == "bytes":
                    row["labels_sha256"] = labels_hash.hexdigest()
                if sync:
                    row["transition"] = [b.memory.transition.tolist() for b in model.blocks]
                if any(
                    row[k] != expected[k]
                    for k in ("tokens", "count", "data_sha256", "labels_sha256")
                    if k in expected
                ):
                    raise ValueError(f"Training batch mismatch at {i}")
                print(json.dumps(row, allow_nan=False), file=log)
                print(
                    run.parent.name,
                    stage,
                    i,
                    round(correct / total, 5),
                    round(row["ce"], 5),
                    round(row["seconds"], 1),
                    flush=True,
                )
                total = correct = 0
    if ref or row["step"] != steps:
        raise ValueError("Missing reference steps")
    torch.save({"meta": meta, "model": model.state_dict(), "last": row}, run / "final.tmp")
    (run / "final.tmp").rename(run / "final.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("task", choices=tuple(factory.VOCAB))
    p.add_argument("mode", choices=MODES)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--stage", choices=("phase", "sync", "reuse"), default="phase")
    train(**vars(p.parse_args()))
