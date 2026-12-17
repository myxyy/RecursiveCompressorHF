"""Evaluate SET/GET with generated feedback and the historical silent-key test."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from exp.soft_logkv.dialogue import audit as recount, feedback, run_group
from exp.streaming.in_domain import data, measure
from exp.trace_logkv.audit import sha

CHUNK, BATCH = 4096, 4
REPLAY = 997
TRIALS = (("free", 50000, 4, 65536), ("stress", 60000, 16, None))


def audit(run):
    """Recount each transcript on CPU, retaining the alternate-chunk sensitivity check."""
    if not __debug__:
        raise RuntimeError("Enable assertions for the SET/GET audit")
    run = Path(run)
    info = json.loads((run / "dialogue/summary.json").read_text())
    assert info["task"] == info["train"]["task"] == "dialogue"
    assert info["train"] == torch.load(run / "final.pt", map_location="cpu", weights_only=True)["meta"]
    result = recount(run)
    domain = result["in_domain"]
    assert domain["get_count"] == 4131 and 0 <= domain["get_correct"] <= domain["get_count"]
    assert domain["get_accuracy"] == domain["get_correct"] / domain["get_count"]
    assert math.isfinite(domain["nll"]) and domain["nll"] == domain["nll_sum"] / domain["tokens"]
    assert result["stress"]["questions"] == 128
    assert info["result"]["stress"]["accuracy"] == result["stress"]["correct"] / 128
    for name, seed, replicas, length in TRIALS:
        trial = info["result"][name]
        assert trial["seed"] == seed
        if length is not None:
            assert len(trial["replicas"]) == replicas and trial["requested_length"] == length
        else:
            assert trial["replicas"] == replicas
        check = result["feedback"][name]
        assert check["chunk"] == CHUNK and check["batch"] == BATCH
    # An alternate chunk may change a near tie under BF16. Keep the observed
    # mismatches separate from the required same-chunk exact greedy replay.
    alt = info["replay_997"]
    assert alt["chunk"] == REPLAY and alt["batch"] == BATCH
    assert alt["response_tokens"] == result["feedback"]["free"]["response_tokens"]
    assert 0 <= alt["changed"] <= alt["response_tokens"]
    result["replay_997"] = alt
    return result


@torch.inference_mode()
def evaluate(run):
    from .train import load
    run = Path(run)
    checkpoint = run / "final.pt"
    model, meta = load(checkpoint)
    assert meta["task"] == "dialogue"
    model.cuda().eval()
    device = next(model.parameters()).device
    folder = run / "dialogue"
    folder.mkdir(exist_ok=False)
    start = time.monotonic()
    checks, hashes = {}, {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = dict(in_domain=measure(model, data("dialogue", 2048), device))
        for name, seed, replicas, length in TRIALS:
            path = folder / (name + ".jsonl")
            result[name] = run_group(model, device, path, seed, replicas, length, CHUNK, BATCH)
            checks[name] = feedback(model, device, path, replicas, CHUNK, BATCH)
            if checks[name]["changed"]:
                raise ValueError(f"Greedy replay mismatch for {name}: {checks[name]}")
            hashes[name] = sha(path)
        alternate = feedback(model, device, folder / "free.jsonl", 4, REPLAY, BATCH)
    record = dict(task="dialogue", train=meta, checkpoint_sha256=sha(checkpoint),
                  result=result, feedback=checks, replay_997=alternate, raw_sha256=hashes,
                  seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    print(run.name, "late GET", result["free"]["windows"]["32768-65536"],
          "held", result["stress"]["correct"], "alternate replay", alternate, flush=True)
    return record


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for SET/GET evaluation")
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate(args.run)
