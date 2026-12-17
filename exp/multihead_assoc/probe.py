"""Measure GET routing and dependence on individual memory outputs."""

import torch

from exp.ablate_logkv import transfer
from exp.streaming import tasks


def _masks(x, y):
    # Targets are shifted left. ASSISTANT predicts the value two inputs after key.
    get = (y >= tasks.VALUES[0]) & (y <= tasks.VALUES[-1])
    row, pos = get.nonzero(as_tuple=True)
    if not len(row) or (pos < 3).any() or not (
            (x[row, pos-3] == tasks.GET) & (x[row, pos-1] == tasks.EOT)
            & (x[row, pos] == tasks.ASSISTANT)
            & (x[row, pos-2] >= tasks.KEYS[0]) & (x[row, pos-2] <= tasks.KEYS[-1])).all():
        raise ValueError("Expected dialogue GET value targets")
    keys = torch.zeros_like(get)
    keys[row, pos-2] = True
    write = torch.zeros_like(get)
    write[:, 2:] = x[:, :-2] == tasks.SET
    return get, keys, write


def _pass(model, x, y, masks, device, *, trace=False, chunk=transfer.CHUNK):
    get, keys, write = masks
    correct = 0
    reads, writes = [], []
    # An autocast cache must never reuse a cast of the unmasked output weight.
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda",
                        cache_enabled=False):
        for i in range(0, len(x), transfer.BATCH):
            rows = slice(i, i + transfer.BATCH)
            cache = None
            for j in range(0, x.size(1), chunk):
                ix = rows, slice(j, j + chunk)
                trace_log = [] if trace else None
                logits, cache = model.step(x[ix].to(device), cache, diag=trace_log)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite probe logits")
                correct += int(((logits.argmax(-1).cpu() == y[ix]) & get[ix]).sum())
                if trace:
                    (u, read), = trace_log
                    if read.ndim == 3:
                        u, read = u.unsqueeze(2), read.unsqueeze(2)
                    sel = keys[ix]
                    reads.append((x[ix][sel], read[sel.to(device)].float().cpu()))
                    writes.append(u[write[ix].to(device)].float().sum(-1).cpu())
    if not trace:
        return correct
    ids, weights = (torch.cat(group) for group in zip(*reads, strict=True))
    return correct, ids, weights, torch.cat(writes)


@torch.inference_mode()
def evaluate(model, device, *, data=None, streams=8, length=8192, chunk=transfer.CHUNK):
    """Use gold dialogue inputs for every pass, starting each with an empty cache.

    Each key's dominant address maximizes its average read distribution at GET
    key positions. Counts are computed within each head. Column ablation acts
    on the full sequence and leaves all other model weights untouched.
    """
    if min(streams, length, chunk) < 1:
        raise ValueError("Invalid probe dimensions")
    if data is None:
        data = transfer.examples("dialogue")[0]
    x, y = (t[:streams, :length].cpu() for t in data[:2])
    if x.shape != (streams, length) or x.shape != y.shape:
        raise ValueError("Dialogue inputs too short or misaligned")
    masks = _masks(x, y)
    device = torch.device(device)
    model.to(device).eval()
    heads = getattr(model, "heads", 1)
    weight = model.out.weight
    width, remainder = divmod(weight.size(1), heads)
    if remainder or not width:
        raise ValueError("Expected equally sized concatenated head outputs")
    correct, keys, read, write = _pass(model, x, y, masks, device, trace=True, chunk=chunk)
    if read.ndim != 3 or read.size(1) != heads or write.shape[1:] != (heads,):
        raise ValueError("Unexpected memory head layout")
    n = len(keys)
    observed, inverse, counts = keys.unique(sorted=True, return_inverse=True, return_counts=True)
    dominant = torch.stack([read[keys == key].mean(0).argmax(-1) for key in observed])
    peak, address = read.max(-1)
    stability = (address == dominant[inverse]).float().mean(0)
    rows = []
    original = weight.clone()
    try:
        for h in range(heads):
            weight.copy_(original)
            weight[:, h*width:(h+1)*width].zero_()
            hits = _pass(model, x, y, masks, device, chunk=chunk)
            rows.append(dict(head=h, without_correct=hits, without_accuracy=hits/n,
                             accuracy_drop=(correct-hits)/n,
                             mean_peak_read=float(peak[:, h].mean()),
                             dominant_agreement=float(stability[h]),
                             distinct_dominant_slots=int(dominant[:, h].unique().numel()),
                             mean_set_write=float(write[:, h].mean()) if len(write) else None))
        if heads == 1:
            all_off = rows[0]["without_correct"]
        else:
            weight.zero_()
            all_off = _pass(model, x, y, masks, device, chunk=chunk)
    finally:
        weight.copy_(original)
    return dict(streams=streams, length=length, chunk=chunk, heads=heads,
                inputs_sha256=transfer.sha(x), targets_sha256=transfer.sha(y),
                get_count=n, get_correct=correct, get_accuracy=correct/n,
                get_counts_by_key=dict(zip(map(str, observed.tolist()), counts.tolist(), strict=True)),
                set_count=len(write), all_off_correct=all_off, all_off_accuracy=all_off/n,
                distinct_dominant_tuples=len(dominant.unique(dim=0)), per_head=rows)
