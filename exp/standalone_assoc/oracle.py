"""Gold-prefix streaming metrics for the standalone memory and its controls."""

import torch
from torch.nn import functional as F

from exp.ablate_logkv.transfer import BATCH, CHUNK, WINDOWS, sha
from exp.streaming import tasks


def _get_ages(x):
    """Turns since the latest SET of the queried key, across all chunk/window edges."""
    ages = []
    for row in x.tolist():
        age = [0] * len(row)
        last_set = {}
        turn = 0
        for i, token in enumerate(row):
            if token == tasks.USER:
                turn += 1
            elif token == tasks.SET and i + 1 < len(row):
                last_set[row[i + 1]] = turn
            elif token == tasks.GET and i + 3 < len(row):
                # GET, key, EOT, ASSISTANT. The last input predicts the value.
                age[i + 3] = turn - last_set[row[i + 1]]
        ages.append(age)
    return torch.tensor(ages)


def _accuracy(mask, correct):
    n, k = int(mask.sum()), int((correct & mask).sum())
    return dict(count=n, correct=k, accuracy=k/n if n else None)


def _dialogue(x, y, pred, windows):
    ages = _get_ages(x)
    get = (y >= tasks.VALUES[0]) & (y <= tasks.VALUES[-1])
    if not torch.equal(ages > 0, get):
        raise ValueError("GET positions disagree with the shifted targets")
    rows = {}
    for a, b in windows:
        gold, answer = y[:, a:b], pred[:, a:b]
        hit, mask, age = gold == answer, get[:, a:b], ages[:, a:b]
        # A GET on the last position still counts for value-only accuracy.
        complete = mask[:, :-1] & gold[:, 1:].eq(tasks.EOT)
        row = dict(tokens=gold.numel(), get_predictions_sha256=sha(answer[mask]))
        row.update({f"get_{k}": v for k, v in _accuracy(mask, hit).items()})
        exact = _accuracy(complete, hit[:, :-1] & hit[:, 1:])
        row.update({f"complete_get_{k}": v for k, v in exact.items()})
        row["by_age_turns"] = {
            "1-8": _accuracy(mask & (age <= 8), hit),
            "9-32": _accuracy((age >= 9) & (age <= 32), hit),
            "33-128": _accuracy((age >= 33) & (age <= 128), hit),
            "129+": _accuracy(age >= 129, hit),
        }
        rows[f"{a}-{b}"] = row
    return rows


def _pcfg(y, legal, scores, windows):
    nll = F.cross_entropy(scores.transpose(1, 2), y, reduction="none")
    illegal = (scores.softmax(-1) * ~legal).sum(-1)
    lo, hi = tasks.CLOSE[0], tasks.CLOSE[-1] + 1
    close = (y >= lo) & (y < hi)
    # Condition on a true close and compare all four types, without a legality mask.
    hit = (scores[..., lo:hi].argmax(-1) + lo) == y
    rows = {}
    for a, b in windows:
        stats = _accuracy(close[:, a:b], hit[:, a:b])
        rows[f"{a}-{b}"] = dict(
            tokens=y[:, a:b].numel(), nll=float(nll[:, a:b].double().mean()),
            illegal_probability=float(illegal[:, a:b].double().mean()),
            close_count=stats["count"], close_correct=stats["correct"],
            close_accuracy=stats["accuracy"])
    return rows


@torch.inference_mode()
def evaluate(model, task, data, device, *, windows=WINDOWS, chunk=CHUNK, immediate=False):
    """Evaluate on exp.ablate_logkv.transfer.examples(task)[0] with fresh states."""
    x, y, legal = data
    if task not in ("dialogue", "pcfg"):
        raise ValueError(task)
    if x.shape != y.shape or not all(0 <= a < b <= x.size(1) for a, b in windows):
        raise ValueError("Invalid gold-prefix evaluation lengths")
    device = torch.device(device)
    model.to(device).eval()
    results = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for part in x.split(BATCH):
            cache, pieces = None, []
            for block in part.split(chunk, dim=1):
                logits, cache = model.step(block.to(device), cache)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite logits")
                pieces.append(logits.argmax(-1).cpu() if task == "dialogue" else logits.float())
            results.append(torch.cat(pieces, dim=1))
    pred = torch.cat(results)
    if task == "dialogue":
        if immediate:
            # Report value metrics at the same query indices as the original.
            # An early classification cannot be scored as a generated reply.
            pred = F.pad(pred[:, :-2], (2, 0), value=-1)
        rows = _dialogue(x, y, pred, windows)
        if immediate:
            for row in rows.values():
                for key in list(row):
                    if key.startswith("complete_"):
                        del row[key]
        return rows
    from .pcfg_depth import breakdown
    rows = _pcfg(y.to(device), legal.to(device), pred, windows)
    for key, groups in breakdown(x, y, pred, windows).items():
        rows[key].update(groups)
    return rows
