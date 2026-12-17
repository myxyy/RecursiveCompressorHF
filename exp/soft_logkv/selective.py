"""Evaluate fixed-M10 Selective Copying on six archived sets and inspect slot use."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch

from exp.selective_copying import task


ARCHIVE = (Path(__file__).resolve().parents[2] / "doc/experiments/logkv-causal-conv-20260914"
           / "results/selective-copying/digits_final.json")
HORIZONS = (1, 128, 1024, 2048, 8192, 131072)
PROBE = 8192
CHUNK = 4096
N = 256
BATCH = 32
M = task.MEMORY_LEN


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@lru_cache(maxsize=1)
def archived():
    source = json.loads(ARCHIVE.read_text())
    sets = {}
    for t in HORIZONS:
        y, p = (torch.tensor([seq for part in source[str(t)] for seq in part[k]])
                for k in ("target", "positions"))
        assert y.shape == p.shape == (N, M)
        assert y.min() >= 1 and y.max() < task.MARKER
        assert p.min() >= 0 and p.max() < t + M - 1 and (p[:, 1:] > p[:, :-1]).all()
        sets[t] = y, p
    return sets


def inputs(t, y, p):
    x = torch.full((len(y), task.seq_len_for(t)), task.BLANK, dtype=torch.long)
    x.scatter_(1, p, y)
    x[:, -task.MARKER_LEN:] = task.MARKER
    return x


def trace_summary(x, positions, trace):
    """Keep exact digit and marker writes, answer reads and intervening attenuation.

    The first answer reads the state *after* the initial marker, excluding
    its own write. Reverse products include all steps after each digit up
    to that initial marker. This handles exact retention and exact erasure.
    """
    u = torch.cat([a for a, _ in trace], dim=1)
    r = torch.cat([b[:, -M:] for _, b in trace], dim=1)[:, -M:]
    b, length, slots = u.shape
    assert (b, length) == x.shape and r.shape == (b, M, slots)
    assert (u >= 0).all() and (u <= 1).all()
    index = positions.to(u.device).unsqueeze(-1).expand(-1, -1, slots)
    keep = (1 - u[:, :-M].flip(1).double()).cumprod(1)
    samples = dict(
        writes=u.gather(1, index),
        first_survival=keep.gather(1, (length - M - 2) - index),
        marker_writes=u[:, -task.MARKER_LEN:],
        reads=r,
        nonzero=(u != 0).sum((1, 2)),
        blank_gate=(u.sum(-1) * x.to(u.device).eq(task.BLANK)).double().sum(1),
    )
    return {k: v.cpu() for k, v in samples.items()}


def address_metrics(samples, y, length):
    """Mean direct coefficient from digit j's value to pre-projection read i.

    This is a conditional decomposition at observed addresses, not a gradient
    through the routing network, underlying LogKV or any dynamic key updates.
    """
    u, first, markers, r = (samples[k].double() for k in
                            ("writes", "first_survival", "marker_writes", "reads"))
    assert u.shape == r.shape == first.shape and u.shape[:2] == y.shape
    assert markers.shape == (len(y), task.MARKER_LEN, u.size(-1))
    for a in (u, first, markers, r):
        assert (a >= 0).all() and (a <= 1).all()
    assert (r.sum(-1) - 1).abs().max() < 1e-5
    # For answers 2..10, retain through preceding answer writes as well.
    carry = (1 - markers[:, 1:-1]).cumprod(1)
    read = r * torch.cat((torch.ones_like(r[:, :1]), carry), dim=1)
    matrix = (read @ (u * first).transpose(1, 2)).mean(0)
    mass = float(matrix.sum() / M)
    diagonal = float(matrix.diagonal().mean())
    assert 0 <= diagonal <= mass + 1e-10 and mass <= 1 + 1e-5

    gate = u.sum(-1, keepdim=True)
    write = u / gate.clamp_min(1e-300)
    i, j = torch.triu_indices(M, M, offset=1)
    comparable = (gate[:, i, 0] > 0) & (gate[:, j, 0] > 0)
    same = (y[:, i] == y[:, j]) & comparable
    different = (y[:, i] != y[:, j]) & comparable
    tv = (write[:, i] - write[:, j]).abs().sum(-1) / 2
    top = write.argmax(-1)
    read_ids = r.argmax(-1)
    active = int(samples["nonzero"].sum())
    total = len(y) * length
    assert 0 <= active <= total * u.size(-1)
    return dict(
        T=length - task.seq_len_for(0), n=len(y), slots=u.size(-1),
        same_pairs=int(same.sum()), excluded_pairs=int((~comparable).sum()),
        same_tv=float(tv[same].mean()) if same.any() else None,
        different_tv=float(tv[different].mean()) if different.any() else None,
        same_top1=int(((top[:, i] == top[:, j]) & same).sum()),
        all_10_reads_same=int((read_ids == read_ids[:, :1]).all(1).sum()),
        mean_read_tv=float((r[:, 1:] - r[:, :-1]).abs().sum(-1).mean() / 2),
        mean_top1prob=float(r.amax(-1).mean()),
        mean_write_slots=active / total, write_zero_fraction=1 - active / (total * u.size(-1)),
        gate_zero=float(samples["blank_gate"].mean() / (length - task.MARKER_LEN - M)),
        gate_digits=float(gate.mean()), gate_markers=float(markers.sum(-1).mean()),
        digit_mass=mass, diag_mass=diagonal,
        diag_fraction=diagonal / mass if mass else None, matrix=matrix.tolist())


def recount(raw):
    sets = archived()
    assert raw["archive_sha256"] == sha(ARCHIVE)
    assert tuple(row["T"] for row in raw["rows"]) == HORIZONS
    rows = []
    for item in raw["rows"]:
        t = item["T"]
        y, p = sets[t]
        assert torch.equal(item["targets"], y) and torch.equal(item["positions"], p)
        z = item["logits"]
        assert z.shape[:2] == y.shape and z.shape[2] >= task.VOCAB_SIZE and z.isfinite().all()
        hit = z.argmax(-1).eq(y)
        rows.append(dict(T=t, n=len(y), exact=int(hit.all(-1).sum()),
                         digits=int(hit.sum()), bypos=hit.sum(0).tolist()))
    detail = address_metrics(raw["observations"], sets[PROBE][0], task.seq_len_for(PROBE))
    return dict(rows=rows, address=detail, archive_sha256=raw["archive_sha256"],
                chunk=CHUNK, batch=BATCH)


def audit(run):
    """Recalculate counts and diagnostics from stored CPU tensors."""
    if not __debug__:
        raise RuntimeError("Run audit with assertions enabled")
    run = Path(run)
    folder = run / "selective"
    saved = json.loads((folder / "summary.json").read_text())
    checkpoint = run / "final.pt"
    assert saved["checkpoint_sha256"] == sha(checkpoint)
    assert saved["train"] == torch.load(checkpoint, map_location="cpu", weights_only=True)["meta"]
    assert saved["raw_sha256"] == sha(folder / "predictions.pt")
    raw = torch.load(folder / "predictions.pt", map_location="cpu", weights_only=True)
    result = recount(raw)
    assert result == saved["result"]
    return result


@torch.inference_mode()
def evaluate(model, folder):
    raw = dict(archive_sha256=sha(ARCHIVE), rows=[])
    for t, (y, p) in archived().items():
        answers, probes = [], []
        for i in range(0, N, BATCH):
            pos = p[i:i+BATCH]
            x = inputs(t, y[i:i+BATCH], pos)
            state, tail = None, []
            diag = [] if t == PROBE else None
            for block in x.split(CHUNK, 1):
                z, state = model.step(block.cuda(), state, diag=diag)
                tail.append(z[:, -M:].float().cpu())
            answers.append(torch.cat(tail, dim=1)[:, -M:].clone())
            if diag is not None:
                probes.append(trace_summary(x, pos, diag))
        z = torch.cat(answers)
        if probes:
            raw["observations"] = {k: torch.cat([a[k] for a in probes]) for k in probes[0]}
        raw["rows"].append(dict(T=t, targets=y, positions=p, logits=z))
        hit = z.argmax(-1).eq(y)
        print(t, "exact", int(hit.all(1).sum()), "digits", int(hit.sum()), flush=True)
    torch.save(raw, folder / "predictions.pt")
    return recount(raw)


def main():
    from .train import load

    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    checkpoint = run / "final.pt"
    model, meta = load(checkpoint)
    model.cuda().eval()
    folder = run / "selective"
    folder.mkdir(exist_ok=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = evaluate(model, folder)
    record = dict(checkpoint_sha256=sha(checkpoint), train=meta, result=result,
                  raw_sha256=sha(folder / "predictions.pt"))
    (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
