"""Give the paired copying curriculum longer uninterrupted histories."""

import json
from hashlib import sha256
from itertools import islice

import torch

from exp.stacked_assoc import factory as stacked
from exp.sync_logkv.train import batches as paused_batches

STEPS = 200
WARMUP = 60
ROWS = 32
JOIN = 4


def batches(seed):
    """Keep the first 60 updates intact, then carry state across four rows."""
    original = paused_batches(seed, ROWS, paused=True)
    for step, (x, y) in enumerate(islice(original, STEPS), 1):
        if step > WARMUP:
            x = x.reshape(ROWS // JOIN, -1)
            y = y.reshape(ROWS // JOIN, -1)
        yield x, y


def _summarize(source, *, joined):
    # The historical training digest omits shapes, so also hash the boundaries.
    data, shapes = sha256(), sha256()
    tokens = digits = rows = max_length = max_digits = interval = 0
    beyond = {str(n): {"digits": 0, "rows": 0, "steps": 0} for n in range(32, 160, 32)}
    log = []
    for step, (x, y) in enumerate(islice(source, STEPS), 1):
        group = JOIN if joined and step > WARMUP else 1
        if x.shape != y.shape or len(x) != ROWS // group or x.size(1) % group or (y < 0).any():
            raise ValueError(f"Unexpected copying batch at step {step}")
        shapes.update(f"{len(x)}x{x.size(1)}\n".encode())
        for tensor in (x, y):
            data.update(tensor.numpy().tobytes())
        tokens += x.numel()
        counts = (y > 0).sum(1)
        num_targets = int(counts.sum())
        interval += num_targets
        digits += num_targets
        rows += len(x)
        max_length = max(max_length, x.size(1))
        max_digits = max(max_digits, int(counts.max()))
        for boundary, totals in beyond.items():
            extra = (counts - int(boundary)).clamp_min(0)
            totals["digits"] += int(extra.sum())
            totals["rows"] += int(extra.count_nonzero())
            totals["steps"] += int(extra.any())
        if step == 1 or step % 20 == 0:
            log.append(
                {"step": step, "tokens": tokens, "count": interval, "data_sha256": data.hexdigest()}
            )
            interval = 0
    if not log or log[-1]["step"] != STEPS:
        raise ValueError("Truncated copying curriculum")
    for totals in beyond.values():
        totals["share"] = totals["digits"] / digits
    return {
        "rows": rows,
        "tokens": tokens,
        "digits": digits,
        "max_length": max_length,
        "max_digits": max_digits,
        "beyond": beyond,
        "data_sha256": data.hexdigest(),
        "shapes_sha256": shapes.hexdigest(),
        "log": log,
    }


def audit(seed):
    """Replay both layouts and verify every logged prefix against the d4 run.

    Counts beyond 32, 64, ... measure exposure to long sequences of digits.
    They need not equal the number of visits to a particular learned address.
    """
    path = stacked.path(stacked.ROOT, "selective", "d4", seed, "sync").parent / "train.jsonl"
    history = [json.loads(line) for line in path.read_text().splitlines()]
    sync = _summarize(paused_batches(seed, ROWS, paused=True), joined=False)
    reuse = _summarize(batches(seed), joined=True)
    if sync["log"] != reuse["log"] or len(history) != len(sync["log"]):
        raise ValueError("Different number of updates or different token streams")
    for row, old in zip(sync["log"], history, strict=True):
        if any(old[k] != v for k, v in row.items()):
            raise ValueError(f"Mismatch with {path} at update {row['step']}")
    return {
        "seed": seed,
        "steps": STEPS,
        "warmup": WARMUP,
        "join": JOIN,
        "reference": str(path),
        "sync": sync,
        "reuse": reuse,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([audit(seed) for seed in (0, 1)], indent=2))
