"""Train paired controls on the original SET/GET and PCFG batches or MiniPile."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from exp.ablate_logkv import train as old
from exp.streaming import tasks
from models.phase_logkv import PhaseLogKV, configuration
from models.standalone_assoc import configure
from .evaluate import ROOT

BYTE_STEPS = 800
BYTE_BATCH = 16


def make(task, mode, seed):
    if task == "bytes":
        torch.manual_seed(seed)
        model = PhaseLogKV(configuration("contextual", 256))
        h = hashlib.sha256()
        for p in model.parameters():
            h.update(p.detach().numpy().tobytes())
        initial = h.hexdigest()
    else:
        model, initial = old.pre.make("contextual", seed, task)
    key = hashlib.sha256(model.addr.detach().numpy().tobytes()).hexdigest()
    return configure(model, "point" if mode == "aligned" else mode.removeprefix("aligned_")), initial, key


def restore(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    m = obj["meta"]
    model = make(m["task"], m["mode"], m["seed"])[0]
    model.load_state_dict(obj["model"])
    return model.eval()


def immediate(x, y):
    """Classify the value at the GET key, two positions before ASSISTANT."""
    mask = (y >= tasks.VALUES[0]) & (y <= tasks.VALUES[-1])
    r, c = mask.nonzero(as_tuple=True)
    assert (c >= 3).all() and (x[r, c] == tasks.ASSISTANT).all()
    assert (x[r, c-3] == tasks.GET).all() and (x[r, c-1] == tasks.EOT).all()
    assert ((x[r, c-2] >= tasks.KEYS[0]) & (x[r, c-2] <= tasks.KEYS[-1])).all()
    assert (y[r, c-2] == -100).all()
    out = y.masked_fill(mask, -100)
    out[r, c-2] = y[r, c]
    return out


def synthetic(root, task, seed):
    cache = root / "data" / f"{task}-{seed}.pt"
    if cache.exists():
        for x, y in torch.load(cache, map_location="cpu", weights_only=True):
            yield x.long(), y.long()
    else:
        yield from old.pre.training_batches(task, seed, "standard")


def byte_batches(data, seed):
    gen = torch.Generator().manual_seed(71000 + seed)
    rows = torch.randperm(len(data), generator=gen)[:BYTE_STEPS * BYTE_BATCH]
    for ids in rows.view(BYTE_STEPS, BYTE_BATCH):
        batch = data[ids]
        yield batch[:, :-1], batch[:, 1:]


def train(root, task, mode, seed):
    if mode.startswith("aligned") and task != "dialogue":
        raise ValueError(mode)
    run = root / f"{task}-{mode}-{seed}" / "phase"
    run.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("high")
    model, initial, key = make(task, mode, seed)
    if task == "bytes":
        from . import bytes_data
        pool, valid, data_info = bytes_data.load()
        data = byte_batches(pool, seed)
        steps = BYTE_STEPS
        ref = {}
    else:
        parent = old.adapt.BASE / f"{task}-contextual-{seed}"
        cfg = json.loads((parent / "config.json").read_text())
        assert cfg["shared_init"] == initial and cfg["address_init"] == key
        ref = {v["step"]: v for v in map(json.loads, (parent/"train.jsonl").read_text().splitlines())}
        data_info = dict(reference=str(parent), immediate=mode.startswith("aligned"))
        data = synthetic(root, task, seed)
        steps = old.pre.STEPS
    meta = dict(mode=mode, seed=seed, task=task, data=data_info,
                steps=steps, init=initial, address_init=key, config=asdict(model.config),
                parameters=sum(p.numel() for p in model.parameters()),
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    (run/"config.json").write_text(json.dumps(meta, indent=2))
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=True)
    h, labels = hashlib.sha256(), hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tokens = 0
    with (run/"train.jsonl").open("x", buffering=1) as log:
        for i in range(1, steps + 1):
            x, y = next(data)
            tokens += x.numel()
            for t in x, y:
                h.update(t.numpy().tobytes())
            if mode.startswith("aligned"):
                y = immediate(x, y)
            labels.update(y.numpy().tobytes())
            x, y = x.cuda(), y.cuda()
            rate = .002 * min(i/80, 1.) * (.55 + .45*math.cos(math.pi*max(0, i-80)/(steps-80)))
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x, labels=y)
            result.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if i in ref or task == "bytes" and (i == 1 or i % 100 == 0):
                if task != "bytes":
                    expected = ref.pop(i)
                    assert expected["data_sha256"] == h.hexdigest() and expected["tokens"] == tokens
                row = dict(step=i, ce=float(result.ce.detach()), loss=float(result.loss.detach()),
                           grad=float(norm), tokens=tokens, data_sha256=h.hexdigest(),
                           labels_sha256=labels.hexdigest(), seconds=time.perf_counter()-start,
                           peak=torch.cuda.max_memory_allocated())
                print(json.dumps(row, allow_nan=False), file=log)
                print(run.parent.name, i, round(row["ce"], 4), round(row["seconds"], 1), flush=True)
    assert not ref and row["step"] == steps
    torch.save(dict(meta=meta, model=model.state_dict(), last=row), run/"final.tmp")
    (run/"final.tmp").rename(run/"final.pt")
    if task == "bytes":
        from . import bytes_eval
        result = bytes_eval.evaluate(model, valid, "cuda")
        result["model_sha256"] = old.adapt.digest(run/"final.pt")
        (run/"eval.json").write_text(json.dumps(result, allow_nan=False))
        print(run.parent.name, result["carry"]["0-2048"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("task", choices=("dialogue", "pcfg", "bytes"))
    p.add_argument("modes", nargs="+")
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    for mode in args.modes:
        train(args.root, args.task, mode, args.seed)
