"""Re-run the two historical stages with a smaller backbone from step one."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from exp.phase_logkv import train as pre
from exp.sync_logkv import train as adapt
from models.ablate_logkv import restrict
from models.phase_logkv import configuration
from models.sync_logkv import SyncLogKV

ROOT = adapt.ROOT.parent / "ablate-logkv-20261216"
MODES = ("full", "local", "self", "point", "ffn", "bare")


def make(mode, seed, task="selective"):
    model, initial = pre.make("contextual", seed, task)
    for layer in model.layers:
        layer.attention.recompute_attention = False
    return restrict(model, mode), initial


def sync(mode, state):
    model = SyncLogKV(configuration("margin", 10), skip_idle=True, visible=True)
    for layer in model.layers:
        layer.attention.recompute_attention = False
    restrict(model, mode)
    model.load_state_dict(dict(state, transition=torch.zeros_like(model.transition),
                               signal=torch.zeros_like(model.signal)))
    return model


def restore(run):
    obj = torch.load(run/"final.pt", map_location="cpu", weights_only=True)
    m = obj["meta"]
    model = make(m["mode"], m["seed"], m["task"])[0] if m["stage"] == "phase" else restrict(
        SyncLogKV(configuration("margin", 10), skip_idle=True, visible=True), m["mode"])
    model.load_state_dict(obj["model"])
    return model.eval()


def train(mode, seed, stage, root, task="selective"):
    run = root / f"{task}-{mode}-{seed}" / stage
    run.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    first = stage == "phase"
    torch.set_float32_matmul_precision("high" if first else "highest")
    if first:
        parent = adapt.BASE / f"{task}-contextual-{seed}"
        model, initial = make(mode, seed, task)
        cache = root/"data"/f"{task}-{seed}.pt"
        if cache.exists() and task in ("dialogue", "pcfg"):
            saved = torch.load(cache, map_location="cpu", weights_only=True)
            data = ((x.long(), y.long()) for x, y in saved)
        else:
            data = pre.training_batches(task, seed, "standard")
        steps = pre.STEPS
    else:
        assert task == "selective"
        parent = adapt.ROOT / f"margin-visible-{seed}"
        checkpoint = run.parent/"phase"/"final.pt"
        model = sync(mode, torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
        initial = adapt.digest(checkpoint)
        data = adapt.batches(seed, 32, True)
        steps = 200
    ref = [json.loads(line) for line in (parent/"train.jsonl").read_text().splitlines()]
    if first:
        info = json.loads((parent/"config.json").read_text())
        assert info["shared_init"] == initial and info["steps"] == steps
        assert info["address_init"] == hashlib.sha256(model.addr.detach().numpy().tobytes()).hexdigest()
    meta = dict(mode=mode, stage=stage, seed=seed, task=task, reference=str(parent),
                steps=steps, init=initial, config=asdict(model.config),
                parameters=sum(p.numel() for p in model.parameters()),
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    (run/"config.json").write_text(json.dumps(meta, indent=2))
    model.cuda().train()
    if first:
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=True)
    else:
        params = [p for p in model.parameters() if p is not model.transition and p is not model.signal]
        opt = torch.optim.AdamW([dict(params=[model.transition], weight_decay=0.),
                                 dict(params=params, weight_decay=.01),
                                 dict(params=[model.signal], weight_decay=0.)], fused=True)
    stream_hash = hashlib.sha256()
    start = time.perf_counter()
    total = correct = tokens = 0
    with (run/"train.jsonl").open("x", buffering=1) as log:
        for i in range(1, steps+1):
            x, y = next(data)
            tokens += x.numel()
            for t in x,y:
                stream_hash.update(t.numpy().tobytes())
            x, y = x.cuda(), y.cuda()
            if first:
                rate = .002 * min(i/80, 1.) * (.55 + .45*math.cos(math.pi*max(0, i-80)/(steps-80)))
                opt.param_groups[0]["lr"] = rate
            else:
                decay = .55 + .45*math.cos(math.pi*(i-1)/steps)
                for group, rate in zip(opt.param_groups, (.05, .0003, .03)):
                    group["lr"] = rate * decay
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x, labels=y)
            result.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                if not first:
                    model.transition.clamp_(0., 1.)
                mask = y > 0
                if task == "dialogue":
                    mask = (y >= pre.tasks.VALUES[0]) & (y <= pre.tasks.VALUES[-1])
                elif task == "pcfg":
                    mask = y >= 0
                correct += int(((result.logits.argmax(-1) == y) & mask).sum())
                total += int(mask.sum())
                if ref and i == ref[0]["step"]:
                    expected = ref.pop(0)
                    if expected["data_sha256"] != stream_hash.hexdigest() or expected["tokens"] != tokens:
                        raise ValueError("Inputs do not match the paired baseline")
                    row = dict(step=i, ce=float(result.ce), loss=float(result.loss), grad=float(norm),
                               count=total, correct=correct, tokens=tokens, data_sha256=stream_hash.hexdigest(),
                               seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated())
                    print(json.dumps(row, allow_nan=False), file=log)
                    print(run.parent.name, stage, i, round(correct/total, 5), round(row["seconds"], 1), flush=True)
                    total = correct = 0
    assert not ref and row["step"] == steps
    torch.save(dict(meta=meta, model=model.state_dict(), last=row), run/"final.tmp")
    (run/"final.tmp").rename(run/"final.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("seed", type=int)
    p.add_argument("--stage", choices=("phase", "sync", "both"), default="both")
    p.add_argument("--task", choices=("selective", "dialogue", "pcfg"), default="selective")
    p.add_argument("--root", type=Path, default=ROOT)
    opt = p.parse_args()
    for stage in (["phase", "sync"] if opt.stage == "both" else [opt.stage]):
        train(opt.mode, opt.seed, stage, opt.root, opt.task)
