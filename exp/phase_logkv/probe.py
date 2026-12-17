"""Check off-grid delays and the causal role of phase-dependent addressing."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from exp.variable_memory.task import make_batch
from .copy_eval import BATCH, CHUNK, M, N, sha
from .variable import TASKS, answers, counts


SEED = 20261301
HORIZONS = (2051, 8191, 8193)
ABLATE = 8191
CONDITIONS = ("normal", "write_zero", "read_zero", "both_zero", "memory_off")


def examples(task, t):
    # make_batch draws all N payloads before any random placement decisions.
    g = torch.Generator().manual_seed(SEED)
    x, labels = make_batch(TASKS[task], M, t, 0, N, g)
    y = labels[:, -M:].clone()
    p = x[:, :-M-1].nonzero()[:, 1].reshape(N, M).contiguous()
    assert x.shape == (N, t + 2*M) and (x[:, -M-1:] == 9).all()
    assert torch.equal(x.gather(1, p), y) and (y >= 1).all() and (y <= 8).all()
    if task == "copying":
        assert torch.equal(p, torch.arange(M).expand_as(p))
    return x, y, p


def conditions(t):
    return CONDITIONS if t == ABLATE else ("normal",)


@contextmanager
def intervention(model, condition, steps):
    """Change only the phase used to centre a bias, or the projected recall.

    Each step calls bias twice, for inclusive write then exclusive read.
    Fixing a centre at zero retains the bias profile, the content scores,
    phase dynamics and write gates. No checkpoint tensors are modified.
    """
    if condition == "normal":
        yield
        return
    calls = 0
    if condition == "memory_off":
        def silence(module, args, output):
            nonlocal calls
            calls += 1
            return torch.zeros_like(output)

        with model.out.register_forward_hook(silence):
            yield
        assert calls == steps
        return

    assert condition in ("write_zero", "read_zero", "both_zero")
    original = model.bias

    def fixed(x):
        nonlocal calls
        assert x.ndim == 3 and x.size(-1) == 1
        which = "write_zero" if calls % 2 == 0 else "read_zero"
        calls += 1
        return original(torch.zeros_like(x) if condition in (which, "both_zero") else x)

    with patch.object(model, "bias", fixed):
        yield
    assert calls == 2 * steps


def recount(raw):
    assert (raw["seed"], raw["M"], raw["chunk"], raw["batch"]) == (SEED, M, CHUNK, BATCH)
    assert len(raw["sets"]) == len(TASKS) * len(HORIZONS)
    rows = []
    for task in TASKS:
        for t in HORIZONS:
            x, y, p = examples(task, t)
            item = raw["sets"][task, t]
            assert item["inputs_sha256"] == hashlib.sha256(x.numpy()).hexdigest()
            assert torch.equal(item["positions"], p) and torch.equal(item["targets"], y)
            assert torch.equal(raw["sets"]["copying", HORIZONS[0]]["targets"], y)
            assert tuple(item["logits"]) == conditions(t)
            for condition, z in item["logits"].items():
                rows.append(dict(task=task, T=t, n=N, condition=condition, **counts(z, y)))
    return dict(rows=rows, seed=SEED, M=M, chunk=CHUNK, batch=BATCH)


def audit(run):
    """Regenerate paired inputs and rescore all saved logits without a GPU."""
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    run = Path(run)
    checkpoint = run / "final.pt"
    path = run / "probe" / "predictions.pt"
    saved = json.loads((path.parent / "summary.json").read_text())
    assert saved["checkpoint_sha256"] == sha(checkpoint) and saved["raw_sha256"] == sha(path)
    meta = torch.load(checkpoint, weights_only=True, map_location="cpu")["meta"]
    assert saved["train"] == meta and meta["task"] in TASKS
    result = recount(torch.load(path, weights_only=True, map_location="cpu"))
    assert saved["result"] == result
    return result


def evaluate(run, device="cuda"):
    from .train import load

    if not __debug__:
        raise RuntimeError("Enable assertions for evaluation")
    device = torch.device(device)
    run = Path(run)
    checkpoint = run / "final.pt"
    model, meta = load(checkpoint)
    if meta["task"] not in TASKS or not hasattr(model, "bias"):
        raise ValueError("A phase model trained on copying or selective is required")
    model.to(device).eval()
    folder = run / "probe"
    folder.mkdir(exist_ok=False)
    raw = dict(seed=SEED, M=M, chunk=CHUNK, batch=BATCH, sets={})
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for task in TASKS:
            for t in HORIZONS:
                x, y, p = examples(task, t)
                steps = math.ceil(N / BATCH) * math.ceil(x.size(1) / CHUNK)
                logits = {}
                for condition in conditions(t):
                    with intervention(model, condition, steps):
                        logits[condition] = answers(model, x, M, CHUNK)
                    metrics = counts(logits[condition], y)
                    print(task, t, condition, "digits", metrics["digits"],
                          "exact", metrics["exact"], flush=True)
                raw["sets"][task, t] = dict(targets=y, positions=p, logits=logits,
                                             inputs_sha256=hashlib.sha256(x.numpy()).hexdigest())
    result = recount(raw)
    path = folder / "predictions.pt"
    torch.save(raw, path)
    record = dict(checkpoint_sha256=sha(checkpoint), raw_sha256=sha(path),
                  train=meta, result=result)
    (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate(args.run)
