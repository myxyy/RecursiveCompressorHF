"""Post-training interventions and independent checks on the greedy histories."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from exp.streaming import tasks
from exp.streaming.evaluate import dialogue
from .evaluate import load
from .train import COPY, save, schedule_for


def check_feedback(model, run, sequential_length):
    """Every recorded reply must be greedy even when the chunk boundaries move."""
    histories = [[tasks.BOS] for _ in range(4)]
    slots = [[] for _ in histories]
    rows = []
    with (run / "dialogue/free.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            i = row["replica"]
            histories[i].extend(row["prompt"])
            for token in row["fed"]:
                slots[i].append(len(histories[i]))
                histories[i].append(token)
            if row["externally_inserted_eot"]:
                histories[i].append(tasks.EOT)
            if i == 0 and row["start"] < sequential_length:
                rows.append(row)
    changed = count = 0
    for ids, positions in zip(histories, slots):
        ids = torch.tensor([ids], device="cuda")
        positions = torch.tensor(positions, device="cuda")
        state, pred = None, []
        for block in ids.split(997, 1):
            logits, state = model.step(block, state)
            pred.append(logits[0].argmax(-1))
        changed += int((torch.cat(pred)[positions-1] != ids[0, positions]).sum())
        count += len(positions)
    result = dict(chunk=997, response_tokens=count, changed=changed)
    if sequential_length:
        # Also run the original, one-response-token-at-a-time implementation.
        ref = run / "sequential.jsonl"
        dialogue(model, sequential_length, 1, 50000, "free", ref, "cuda")
        compared = list(map(json.loads, ref.read_text().splitlines()))
        result.update(sequential_length=sequential_length, turns=len(compared),
                      reference_turns=len(rows), identical=(
                          len(compared) == len(rows) and all(
                              a[k] == b[k] for a, b in zip(rows, compared)
                              for k in ("prompt", "start", "prediction", "fed", "target"))))
    return result


def score(model, task, pcfg_data=None):
    """Fixed extra sample, teacher forcing for GET to isolate retrieval."""
    if task == "pcfg":
        from exp.streaming.in_domain import measure
        domain = measure(model, pcfg_data, "cuda")
        return {k: domain[k] for k in ("tokens", "nll", "illegal_probability")}
    if task == "dialogue":
        x, y = tasks.batch("dialogue", 8192, 16, random.Random(71000))
        pred = model(x.cuda()).logits.argmax(-1).cpu()
        get = (y[:, :-1] >= tasks.VALUES[0]) & (y[:, :-1] <= tasks.VALUES[-1])
        get[:, :2048] = False
        correct = (pred[:, :-1] == y[:, :-1]) & (pred[:, 1:] == tasks.EOT)
        return dict(n=int(get.sum()), exact=int((get & correct).sum()))
    x, y = COPY[task].make_batch(8192, 64, generator=torch.Generator().manual_seed(71000))
    logits = torch.cat([model(part.cuda()).logits[:, -10:].cpu() for part in x.split(16)])
    tok, exact, _, n = COPY[task].score_logits(logits, y)
    return dict(n=n, exact=exact, digits=tok)


@torch.inference_mode()
def diagnose(run, sequential_length):
    model, meta = load(run / "final.pt")
    model.cuda()
    names = schedule_for(meta["task"])
    result = dict(checkpoint_sha256=hashlib.sha256((run / "final.pt").read_bytes()).hexdigest())
    reader, table = model.reader, model.embedding.weight
    if reader.lags is not None and any(k in COPY for k in names):
        weights = reader.lags(table).softmax(-1)[COPY["copying"].MARKER]
        result.update(marker_lag_weights=weights.tolist(), top_lag=int(weights.argmax()) + 1)
    if "dialogue" in names:
        gate = reader.write(table).sigmoid().squeeze(-1)
        result.update(eot_write=float(gate[tasks.EOT]), min_value_write=float(gate[list(tasks.VALUES)].min()))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if "dialogue" in names:
            result["feedback"] = check_feedback(model, run, sequential_length)
        probes, pcfg_data = {}, None
        if "pcfg" in names:
            from exp.streaming.in_domain import data
            pcfg_data = data("pcfg", 2048)
        conditions = ["intact", "no_successor"]
        if reader.active is not None:
            conditions.extend(["all_active", "no_order"])
        for intervention in conditions:
            # Freshly reloaded, no tuning or optimization.
            test, _ = load(run / "final.pt")
            if intervention == "all_active":
                test.reader.active.fill_(True)
            elif intervention == "no_order":
                test.reader.ordered_value.weight.zero_()
            elif intervention == "no_successor":
                test.reader.successor_value.weight.zero_()
            test.cuda()
            probes[intervention] = {task: score(test, task, pcfg_data) for task in names}
        result["probes"] = probes
    print(result, flush=True)
    save(run / "diagnostics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--sequential-length", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    diagnose(args.run, args.sequential_length)
