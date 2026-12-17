"""Unmasked continuous PCFG generation and scoring on independent gold prefixes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from exp.trace_logkv import pcfg_eval, pcfg_gold
from exp.trace_logkv.audit import sha


CHUNK = 4096


def oracle_info(targets):
    return dict(oracle_seeds=list(range(pcfg_eval.SEED, pcfg_eval.SEED + pcfg_eval.REPLICAS)),
                targets_sha256=hashlib.sha256(targets.numpy().tobytes()).hexdigest(),
                chunk=CHUNK)


def audit(run):
    """Independently parse every generated token and verify gold inputs on CPU.

    Logit-derived NLL and probability aggregates are range-checked. Sampling
    uses temperature 1, so replay checks the actual history, not greedy IDs.
    """
    if not __debug__:
        raise RuntimeError("Enable assertions for PCFG audit")
    run = Path(run)
    checkpoint = run / "final.pt"
    folder = run / "pcfg"
    saved = json.loads((folder / "summary.json").read_text())
    assert saved["checkpoint_sha256"] == sha(checkpoint)
    assert saved["raw_sha256"] == sha(folder / "free.pt")
    assert saved["train"] == torch.load(checkpoint, map_location="cpu", weights_only=True)["meta"]
    assert saved["task"] == saved["train"]["task"] == "pcfg"
    result = saved["result"]
    pcfg_eval.recount_pcfg(folder, result)
    bounds = pcfg_eval.BOUNDS
    gold = result["gold"]
    _, y, _ = pcfg_gold.examples(bounds[-1])
    assert all(gold[k] == v for k, v in oracle_info(y).items())
    assert set(gold["windows"]) == set(result["free"]["windows"])
    for a, b in zip(bounds, bounds[1:]):
        row = gold["windows"][f"{a}-{b}"]
        assert row["tokens"] == pcfg_eval.REPLICAS * (b - a)
        assert math.isfinite(row["nll"]) and row["nll"] >= 0
        assert 0 <= row["illegal_probability"] <= 1
    return result


@torch.inference_mode()
def evaluate(run, device="cuda"):
    from .train import load
    if not __debug__:
        raise RuntimeError("Enable assertions for PCFG evaluation")
    device = torch.device(device)
    run = Path(run)
    checkpoint = run / "final.pt"
    model, meta = load(checkpoint)
    assert meta["task"] == "pcfg" and model.config.vocab_size == 64
    model.to(device).eval()
    folder = run / "pcfg"
    folder.mkdir(exist_ok=False)
    start = time.monotonic()
    result = pcfg_eval.evaluate_pcfg(model, folder)
    bounds = pcfg_eval.BOUNDS
    examples = pcfg_gold.examples(bounds[-1])
    data = [x.to(device) for x in examples]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        windows = pcfg_gold.measure(model, data, bounds=bounds, chunk=CHUNK)
    result["gold"] = dict(**oracle_info(examples[1]), windows=windows)
    record = dict(task="pcfg", train=meta, result=result, checkpoint_sha256=sha(checkpoint),
                  raw_sha256=sha(folder / "free.pt"), seconds=time.monotonic() - start,
                  peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
    (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    late = f"{bounds[-2]}-{bounds[-1]}"
    print(run.name, "late free", result["free"]["windows"][late], "gold", windows[late],
          "seconds", record["seconds"], flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate(args.run)
