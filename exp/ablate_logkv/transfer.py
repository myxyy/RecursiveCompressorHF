"""Paired gold-history probes on the historical dialogue and PCFG PhaseLogKV models.

These are next-token metrics. Correct answers and grammatical continuations are
fed back even when the model makes a mistake. No free-running dialogue is scored.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from exp.streaming import in_domain, tasks
from exp.trace_logkv import pcfg_gold
from models.ablate_logkv import restrict
from .train import ROOT, adapt, pre, restore


CHUNK, BATCH = 4096, 4
WINDOWS = ((0, 2048), (32768, 65536))
MODES = ("full", "local", "self", "point", "ffn")
SEEDS = {"dialogue": range(4), "pcfg": range(2)}


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def examples(task):
    end = WINDOWS[-1][1]
    if task == "pcfg":
        x, y, legal = pcfg_gold.examples(end)
        info = dict(oracle_seeds=list(range(pcfg_gold.SEED, pcfg_gold.SEED + len(x))))
    else:
        # Each row draws a fresh Dialogue seed before generating its own stream.
        # Verify that the first 2k predictions have the original input and target.
        long = in_domain.data(task, end)
        short = in_domain.data(task, WINDOWS[0][1])
        for (a, b, _), (c, d, _) in zip(long, short, strict=True):
            assert torch.equal(a[:, :c.size(1)], c) and torch.equal(b[:, :d.size(1)], d)
        x, y, _ = zip(*long)
        x, y, legal = torch.cat(x), torch.cat(y), None
        info = dict(batch_seeds=list(range(30000, 30004)), streams_per_seed=8)
    info.update(streams=len(x), length=end, inputs_sha256=sha(x), targets_sha256=sha(y))
    return (x, y, legal), info


def dialogue(model, data, device, windows=WINDOWS, chunk=CHUNK):
    x, y, _ = data
    predictions = []
    for part in x.split(BATCH):
        cache, pieces = None, []
        for block in part.split(chunk, 1):
            logits, cache = model.step(block.to(device), cache)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite logits")
            pieces.append(logits.argmax(-1).cpu())
        predictions.append(torch.cat(pieces, dim=1))
    pred = torch.cat(predictions)
    rows = {}
    for a, b in windows:
        gold, answer = y[:, a:b], pred[:, a:b]
        get = (gold >= tasks.VALUES[0]) & (gold <= tasks.VALUES[-1])
        hit = answer == gold
        # Exclude GETs straddling the edge from the two-token metric only.
        complete = get[:, :-1] & gold[:, 1:].eq(tasks.EOT)
        exact = complete & hit[:, :-1] & hit[:, 1:]
        n, k = int(get.sum()), int((hit & get).sum())
        nc, kc = int(complete.sum()), int(exact.sum())
        rows[f"{a}-{b}"] = dict(tokens=gold.numel(), get_count=n, get_correct=k,
                                get_accuracy=k/n if n else None,
                                complete_get_count=nc, complete_get_correct=kc,
                                complete_get_accuracy=kc/nc if nc else None,
                                get_predictions_sha256=sha(answer[get]))
    return rows


def pcfg(model, data, device):
    windows = pcfg_gold.measure(model, [t.to(device) for t in data], chunk=CHUNK)
    return {f"{a}-{b}": windows[f"{a}-{b}"] for a, b in WINDOWS}


def comparison(task, ref, rows, model, device):
    """Keep any BF16 replay differences visible without mixing metric definitions."""
    if task == "dialogue":
        old = ref["in_domain"]
        keys = ("get_count", "get_correct", "complete_get_count", "complete_get_correct")
        stream = rows["0-2048"]
        assert all(stream[k] == old[k] for k in ("get_count", "complete_get_count"))
        result = dict(historical={k: old[k] for k in keys},
                      stream_minus_historical={k: stream[k]-old[k] for k in keys})
        if device.type == "cuda":
            # Historical forward used 8 rows × 2048 tokens, unlike streaming step.
            replay = in_domain.measure(model, in_domain.data(task, 2048), device)
            result["forward_minus_historical"] = {k: replay[k]-old[k] for k in keys}
        return result
    gold = ref["gold"]["windows"]
    assert all(row["tokens"] == gold[w]["tokens"] for w, row in rows.items())
    return {w: {k: row[k] - gold[w][k] for k in ("illegal_probability", "nll")}
            for w, row in rows.items()}


@torch.inference_mode()
def evaluate(task, modes, seeds, retrained, root, output, device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device(device)
    seeds = list(SEEDS[task] if seeds is None else seeds)
    if not __debug__ or not set(seeds) <= set(SEEDS[task]):
        raise ValueError("Enable assertions and use existing parent seeds")
    tag = "-retrained" if retrained else ""
    output = output or root/"transfer"/f"{task}{tag}.json"
    if output.exists():
        raise FileExistsError(output)
    data, info = examples(task)
    rows, missing = [], []
    for seed in seeds:
        parent = adapt.BASE/f"{task}-contextual-{seed}"
        ref = json.loads((parent/task/"summary.json").read_text())
        parent_sha = adapt.digest(parent/"final.pt")
        assert ref["checkpoint_sha256"] == parent_sha
        assert ref["train"]["seed"] == seed and ref["task"] == task
        if task == "pcfg":
            assert info["targets_sha256"] == ref["result"]["gold"]["targets_sha256"]
        for mode in modes:
            run = root/f"{task}-{mode}-{seed}"/"phase" if retrained else parent
            path = run/"final.pt"
            if retrained and not path.is_file():
                missing.append(dict(mode=mode, seed=seed))
                continue
            if retrained:
                meta = torch.load(path, map_location="cpu", weights_only=True)["meta"]
                assert (meta["task"], meta["mode"], meta["seed"], meta["stage"]) == (
                    task, mode, seed, "phase")
                model = restore(run)
            else:
                model, meta = pre.load(path)
                assert meta == ref["train"]
                restrict(model, mode)
            model.to(device).eval()
            start = time.monotonic()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                scores = (dialogue if task == "dialogue" else pcfg)(model, data, device)
                check = comparison(task, ref["result"], scores, model, device) if (
                    not retrained and mode == "full") else None
            row = dict(seed=seed, mode=mode, checkpoint=str(path),
                       checkpoint_sha256=adapt.digest(path), parent_sha256=parent_sha,
                       parameters=sum(p.numel() for p in model.parameters()),
                       windows=scores, historical_check=check, seconds=time.monotonic()-start)
            rows.append(row)
            print(task, seed, mode, scores, "comparison", check, flush=True)
            del model
    if not rows:
        raise FileNotFoundError("No matching checkpoints")
    report = dict(task=task, retrained=retrained, teacher_forced=True, device=str(device),
                  precision="bf16 autocast" if device.type == "cuda" else "fp32",
                  chunk=CHUNK, batch=BATCH, examples=info, rows=rows, missing=missing)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as dst:
        json.dump(report, dst, indent=2, allow_nan=False)
        dst.write("\n")
    print(output, len(rows), "evaluated", len(missing), "missing", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=SEEDS, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--retrained", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    evaluate(**vars(p.parse_args()))
