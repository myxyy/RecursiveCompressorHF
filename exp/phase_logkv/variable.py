"""Probe payload lengths, blank prefixes and transfer between the two copying tasks."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from exp.variable_memory.task import make_batch
from .copy_eval import BATCH, CHUNK, N, sha


TASKS = {"copying": "copying", "selective": "selective-copying"}
LENGTHS = (4, 8, 10, 12, 16, 24, 31, 32, 40)
CASES = tuple((m, 0) for m in LENGTHS) + ((10, 2048),)
HORIZON = 8192
SEED = 20261216
REPLAY = 997


def examples(task, m, prefix):
    """Draw all targets before any positions, pairing both tasks and both prefixes."""
    seed = SEED + m
    generator = torch.Generator().manual_seed(seed)
    x, labels = make_batch(TASKS[task], m, HORIZON, prefix, N, generator)
    targets = labels[:, -m:].clone()
    pos = x[:, :-m-1].nonzero()[:, 1].reshape(N, m).contiguous()
    assert x.shape == (N, prefix + HORIZON + 2*m)
    assert (x[:, -m-1:] == 9).all() and torch.equal(x.gather(1, pos), targets)
    assert (pos >= prefix).all() and (targets >= 1).all() and (targets <= 8).all()
    if task == "copying":
        assert torch.equal(pos, prefix + torch.arange(m).expand_as(pos))
    info = dict(task=task, M=m, T=HORIZON, P=prefix, n=N, seed=seed,
                inputs_sha256=hashlib.sha256(x.numpy()).hexdigest())
    return x, targets, pos, info


@torch.inference_mode()
def answers(model, x, m, chunk):
    device = next(model.parameters()).device
    outputs = []
    for batch in x.split(BATCH):
        state, tail = None, []
        for start in range(0, batch.size(1), chunk):
            block = batch[:, start:start + chunk]
            logits, state = model.step(block.to(device), state)
            first = max(0, batch.size(1) - m - start)
            if first < block.size(1):
                tail.append(logits[:, first:].float().cpu())
        outputs.append(torch.cat(tail, 1))
    return torch.cat(outputs)


def counts(logits, targets):
    assert logits.shape == (*targets.shape, 10) and logits.isfinite().all()
    correct = logits.argmax(-1).eq(targets)
    return dict(digits=int(correct.sum()), exact=int(correct.all(-1).sum()),
                bypos=correct.sum(0).tolist())


def recount(raw):
    """Regenerate every input independently of the checkpoint and check logits on CPU."""
    assert (raw["chunk"], raw["batch"], raw["replay_chunk"]) == (CHUNK, BATCH, REPLAY)
    assert len(raw["rows"]) == len(TASKS) * len(CASES)
    rows, replay = [], []
    for task in TASKS:
        for m, prefix in CASES:
            item = raw["rows"][len(rows)]
            _, targets, pos, info = examples(task, m, prefix)
            assert item["info"] == info
            assert torch.equal(item["targets"], targets) and torch.equal(item["positions"], pos)
            z = item["logits"]
            rows.append(dict(**info, **counts(z, targets)))
            assert ("replay_logits" in item) == ((m, prefix) == (10, 0))
            if "replay_logits" in item:
                alt = item["replay_logits"]
                metrics = counts(alt, targets)
                changed = z.argmax(-1).ne(alt.argmax(-1))
                replay.append(dict(**info, **metrics, chunk=REPLAY, changed=int(changed.sum()),
                                   changed_examples=int(changed.any(1).sum()),
                                   max_abs_delta=float((z - alt).abs().max())))
    return dict(rows=rows, replay_997=replay, chunk=CHUNK, batch=BATCH)


def audit(run):
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    run = Path(run)
    folder = run / "variable"
    checkpoint = run / "final.pt"
    path = folder / "predictions.pt"
    saved = json.loads((folder / "summary.json").read_text())
    assert saved["checkpoint_sha256"] == sha(checkpoint) and saved["raw_sha256"] == sha(path)
    meta = torch.load(checkpoint, weights_only=True, map_location="cpu")["meta"]
    assert saved["train"] == meta and meta["task"] in TASKS
    result = recount(torch.load(path, weights_only=True, map_location="cpu"))
    assert result == saved["result"]
    return result


def evaluate(run, device="cuda"):
    from .train import load

    if not __debug__:
        raise RuntimeError("Enable assertions for evaluation")
    device = torch.device(device)
    run = Path(run)
    checkpoint = run / "final.pt"
    model, meta = load(checkpoint)
    assert meta["task"] in TASKS
    model.to(device).eval()
    folder = run / "variable"
    folder.mkdir(exist_ok=False)
    raw = dict(rows=[], chunk=CHUNK, batch=BATCH, replay_chunk=REPLAY)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for task in TASKS:
            for m, prefix in CASES:
                x, targets, pos, info = examples(task, m, prefix)
                z = answers(model, x, m, CHUNK)
                item = dict(info=info, targets=targets, positions=pos, logits=z)
                if (m, prefix) == (10, 0):
                    item["replay_logits"] = answers(model, x, m, REPLAY)
                raw["rows"].append(item)
                stats = counts(z, targets)
                print(task, "M", m, "P", prefix, "digits", stats["digits"],
                      "exact", stats["exact"], flush=True)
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
