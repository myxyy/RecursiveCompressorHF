"""Streaming fixed-M10 evaluation on the original LogKV benchmark examples."""

import json
from pathlib import Path
import time

import torch

from exp.copying import task as copying
from exp.copying.evaluate import CHUNK_LEN, TOKEN_BUDGET, build_t_grid
from exp.selective_copying import task as selective


TASKS = {module.TASK_NAME: module for module in (copying, selective)}
BASELINE = Path(__file__).resolve().parents[2] / "doc/experiments/logkv-causal-conv-20260914"
SEED = 12345
LONG_T = 2**24


def _examples(module, horizon, rng, extended):
    """Keep RNG calls identical even when execution batches are regrouped."""
    samples = 8 if extended else 256
    length = module.seq_len_for(horizon)
    generation_batch = 4 if extended else min(samples, TOKEN_BUDGET // length)
    rows = min(96, 2**18 // min(CHUNK_LEN, length))
    inputs, targets = [], []
    for offset in range(0, samples, generation_batch):
        b = min(generation_batch, samples - offset)
        ids, labels = module.make_batch(horizon, b, generator=rng, device="cpu")
        inputs.append(ids)
        targets.append(labels[:, -module.MEMORY_LEN:].clone())
        del labels
        if sum(len(x) for x in inputs) >= rows or offset + b == samples:
            x = torch.cat(inputs) if len(inputs) > 1 else inputs[0]
            y = torch.cat(targets)
            inputs.clear()
            targets.clear()
            for start in range(0, len(x), rows):
                ids = x[start:start + rows]
                target = y[start:start + rows]
                data = ids[:, :-module.MARKER_LEN]
                positions = data.nonzero()[:, 1].reshape(len(ids), module.MEMORY_LEN)
                if not torch.equal(data.gather(1, positions), target):
                    raise ValueError(f"Input/target mismatch at T={horizon}")
                yield ids, target, positions


def _answer_logits(model, ids, device):
    """Stream all inputs. Collect even answers split across chunk boundaries."""
    hidden, tail = None, []
    length = ids.size(1)
    report = time.monotonic()
    for start in range(0, length, CHUNK_LEN):
        end = min(start + CHUNK_LEN, length)
        logits, hidden = model.step(ids[:, start:end].to(device), hidden)
        if end > length - copying.MEMORY_LEN:
            first = max(0, length - copying.MEMORY_LEN - start)
            tail.append(logits[:, first:].float().cpu())
        if time.monotonic() - report > 30:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            print(f"Processed {end}/{length} tokens per example", flush=True)
            report = time.monotonic()
    return torch.cat(tail, dim=1)


def _margins(logits, targets):
    index = targets[..., None]
    gold = logits.gather(-1, index).squeeze(-1)
    return gold - logits.scatter(-1, index, -torch.inf).amax(-1)


def audit_copy(path: Path, baseline: Path = BASELINE) -> dict:
    """Recount from saved logits on CPU and compare actual inputs to Conv4."""
    run = torch.load(path, map_location="cpu", weights_only=True)
    task, extended = run["task"], run["extended"]
    if extended:
        archived = json.loads((baseline / "extension-16777216/full.json").read_text())
        reference = {row["T"]: row["records"] for row in archived["rows"]} if task == "copying" else {}
    else:
        archived = json.loads((baseline / "results" / task / "digits_final.json").read_text())
        reference = {int(t): batches for t, batches in archived.items()}
    expected = [LONG_T] if extended else build_t_grid(17)
    if [row["T"] for row in run["rows"]] != expected:
        raise ValueError("Incomplete or reordered horizon grid")
    recounted = []
    for row in run["rows"]:
        t, target, logits = row["T"], row["targets"], row["logits"]
        n = 8 if extended else 256
        if target.shape != (n, copying.MEMORY_LEN) or logits.shape[:2] != target.shape:
            raise ValueError(f"Invalid sample count or answer shape at T={t}")
        if reference:
            gold = torch.tensor([v for batch in reference[t] for v in batch["target"]])
            positions = (torch.arange(copying.MEMORY_LEN).expand_as(gold) if extended else
                         torch.tensor([v for batch in reference[t] for v in batch["positions"]]))
            if not torch.equal(gold, target) or not torch.equal(positions, row["positions"]):
                raise ValueError(f"Archived examples differ at T={t}")
        pred = logits.argmax(-1)
        if (not torch.isfinite(logits).all() or not torch.equal(pred, row["predictions"])
                or not torch.equal(_margins(logits, target), row["margins"])):
            raise ValueError(f"Invalid saved answer at T={t}")
        correct = pred.eq(target)
        counts = dict(T=t, n=n, token_correct=int(correct.sum()),
                      string_correct=int(correct.all(1).sum()), min_margin=float(row["margins"].min()))
        if any(row[k] != v for k, v in counts.items()):
            raise ValueError(f"Inconsistent counts at T={t}")
        recounted.append(counts)
    return dict(historical_inputs_matched=bool(reference), rows=recounted)


@torch.inference_mode()
def evaluate_copy(model, task: str, out: Path, *, extended: bool = False) -> dict:
    """Evaluate one frozen checkpoint and retain every answer logit for audit."""
    module = TASKS[task]
    device = next(model.parameters()).device
    path = out / (task + ("-16m" if extended else "") + ".pt")
    rng = torch.Generator().manual_seed(SEED)
    metadata = dict(task=task, extended=extended, seed=SEED, chunk_len=CHUNK_LEN)
    records, rows = [], []
    for horizon in ([LONG_T] if extended else build_t_grid(17)):
        started = time.monotonic()
        answers, targets, positions = [], [], []
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for ids, target, pos in _examples(module, horizon, rng, extended):
                answers.append(_answer_logits(model, ids, device))
                targets.append(target)
                positions.append(pos)
        logits, target = torch.cat(answers), torch.cat(targets)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Nonfinite answer at T={horizon}")
        tok, exact, total, n = module.score_logits(logits, target)
        margins = _margins(logits, target)
        row = dict(T=horizon, n=n, token_correct=tok, string_correct=exact,
                   min_margin=float(margins.min()), seconds=time.monotonic()-started)
        rows.append(row)
        records.append(dict(**row, targets=target, positions=torch.cat(positions),
                            logits=logits, predictions=logits.argmax(-1), margins=margins))
        print(f"{task} T={horizon} exact={exact}/{n} digits={tok}/{total} "
              f"min_margin={row['min_margin']:.4f} {row['seconds']:.2f}s", flush=True)
    torch.save(dict(**metadata, rows=records), path)
    audit = audit_copy(path)
    return dict(**metadata, records=str(path), rows=rows,
                historical_inputs_matched=audit["historical_inputs_matched"])
