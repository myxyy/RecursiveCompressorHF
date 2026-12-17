"""Paired MiniPile next-byte loss with continuous or chunk-local context."""

import math

import torch
from torch.nn import functional as F

from .bytes_data import PAD, VALID_WIDTH


CHUNK = 256
BATCH = 16
WINDOWS = ((0, 256), (256, 2048), (0, 2048), (1024, 2048))


def _metrics(counts, bits, interior_counts, interior_bits):
    if not torch.isfinite(bits).all():
        raise FloatingPointError("Nonfinite byte loss")
    documents = [{} for _ in range(len(counts))]
    result = {"documents": documents}
    for start, end in WINDOWS:
        name = f"{start}-{end}"
        blocks = slice(start // CHUNK, end // CHUNK)
        n = counts[:, blocks].sum(-1)
        b = bits[:, blocks].sum(-1)
        for row, targets, loss in zip(documents, n.tolist(), b.tolist()):
            row[name] = dict(targets=targets, bits=loss)
        total, loss = int(n.sum()), float(b.sum())
        result[name] = dict(targets=total, bits=loss, bpb=loss / total if total else None)
    n, b = int(interior_counts.sum()), float(interior_bits.sum())
    result["interior"] = dict(targets=n, bits=b, bpb=b / n if n else None)
    for row, n, b in zip(documents, interior_counts.tolist(), interior_bits.tolist(), strict=True):
        row["interior"] = dict(targets=n, bits=b)
    return result


@torch.inference_mode()
def evaluate(model, valid, device):
    """Windows index shifted targets. A reset retains the current input byte."""
    if valid.ndim != 2 or valid.size(1) != VALID_WIDTH or not len(valid):
        raise ValueError(f"Expected nonempty validation rows of width {VALID_WIDTH}")
    device = torch.device(device)
    model.to(device).eval()
    counts = valid[:, 1:].ne(PAD).reshape(len(valid), -1, CHUNK).sum(-1).cpu()
    # Do not let the first few bytes after each reset dominate the conclusion.
    interior_counts = valid[:, 257:].ne(PAD).reshape(len(valid), -1, CHUNK)[:, :, 64:].sum((1, 2)).cpu()
    results = {}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for mode in ("carry", "reset"):
            batches, interior = [], []
            for part in valid.split(BATCH):
                rows = part.to(device)
                cache = None
                losses, extra = [], []
                for start in range(0, VALID_WIDTH - 1, CHUNK):
                    x = rows[:, start:start + CHUNK]
                    y = rows[:, start + 1:start + CHUNK + 1]
                    logits, cache = model.step(x.masked_fill(x == PAD, 0), cache)
                    if mode == "reset":
                        cache = None
                    nll = F.cross_entropy(
                        logits.float().flatten(0, 1), y.reshape(-1),
                        reduction="none", ignore_index=PAD,
                    )
                    losses.append(nll.view_as(y).sum(-1, dtype=torch.float64))
                    if start:
                        extra.append(nll.view_as(y)[:, 64:].sum(-1, dtype=torch.float64))
                interior.append(torch.stack(extra, dim=1).sum(-1))
                batches.append(torch.stack(losses, dim=1))
            results[mode] = _metrics(counts, torch.cat(batches).cpu() / math.log(2),
                                     interior_counts, torch.cat(interior).cpu() / math.log(2))
    return results
