"""Long blank retention, dense writes, and FP32 checks on the actual slot updates."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils._pytree import tree_flatten

from exp.ablate_logkv.transfer import sha
from exp.multihead_assoc.evaluate import store
from exp.sync_logkv.train import digest
from models.overwrite_assoc import guard_coefficients
from models.soft_logkv.modeling import prefix

GAP = 2**20
DENSE = 2**17
CHUNK = 8192


class Monitor:
    """Record the entire scan, retaining only a fixed number of extrema and counts."""

    def __init__(self, initial=None):
        self.initial = self.last = initial
        self.total = 0

    def __call__(self, keep, write, values, updated):
        # keep, write [B,T,H,S], values [B,T,H,D], updated [B,T,H,S,D]
        if not self.total:
            if self.initial is None:
                self.initial = self.last = torch.zeros_like(updated[:, :1])
            self.envelope = self.initial.abs().amax((1, 3))
            self.untouched = torch.ones_like(keep[:, 0], dtype=torch.bool)
            self.leak = torch.zeros_like(keep[:, 0], dtype=torch.float64)
        self.total += keep.numel()
        before = torch.cat((self.last, updated[:, :-1]), 1)
        self.last = updated[:, -1:].clone()
        # Per-example, head, and value coordinate. Includes all candidate values
        # through this chunk, so this tests an envelope, not prefix causality.
        self.envelope = torch.maximum(self.envelope, values.abs().amax(1))
        peak = updated.abs().amax((1, 3))
        # A local FP32 recurrence residual. Each step starts at the preceding
        # computed state, not an independent high-precision reference trajectory.
        residual = write.unsqueeze(-1) * values.unsqueeze(-2)
        residual.addcmul_(before, keep.unsqueeze(-1)).sub_(updated).abs_()
        unit = keep.eq(1)
        idle = unit & write.eq(0)
        self.untouched &= idle.all(1)
        self.leak += (write * unit).sum(1, dtype=torch.float64)
        # Avoid losing a tiny overrun by directly forming keep+write in FP32.
        excess = torch.minimum(keep, write) - (1 - torch.maximum(keep, write))
        maxima = torch.stack(
            [
                -keep.amin(),
                -write.amin(),
                keep.amax(),
                write.amax(),
                excess.amax().relu(),
                values.abs().amax(),
                peak.amax(),
                (peak - self.envelope).amax().relu(),
                residual.amax(),
                (residual.amax(-1) * idle).amax(),
            ]
        )
        counts = torch.stack(
            [
                idle.sum(),
                ((keep < 1) & write.eq(0)).sum(),
                (unit & (write > 0)).sum(),
            ]
        )
        if hasattr(self, "maxima"):
            self.maxima = torch.maximum(self.maxima, maxima)
            self.counts += counts
        else:
            self.maxima, self.counts = maxima, counts

    def summary(self):
        if self.total == 0:
            raise ValueError("No memory updates observed")
        if not torch.isfinite(self.maxima).all():
            raise FloatingPointError("Nonfinite memory, gate, value or scan residual")
        keys = (
            "min_keep",
            "min_write",
            "max_keep",
            "max_write",
            "max_sum_excess",
            "max_abs_value",
            "max_abs_slot",
            "max_envelope_excess",
            "max_scan_residual",
            "max_idle_residual",
        )
        out = dict(zip(keys, self.maxima.tolist(), strict=True))
        out["min_keep"] *= -1
        out["min_write"] *= -1
        idle, erase_only, rounded = self.counts.tolist()
        drift = (self.last - self.initial).abs().amax((1, 4))
        out.update(
            updates=self.total,
            idle=idle,
            erase_only=erase_only,
            unit_keep_positive_write=rounded,
            max_accumulated_unit_keep_write=float(self.leak.amax()),
            slots=self.untouched.numel(),
            untouched=int(self.untouched.sum()),
            max_initial_abs=float(self.initial.abs().amax()),
            max_final_abs=float(self.last.abs().amax()),
            max_drift=float(drift.amax()),
            max_untouched_drift=float((drift * self.untouched).amax()),
        )
        return out


@torch.inference_mode()
def observe(model, ids, initial=None, chunk=CHUNK):
    if chunk < 1 or ids.ndim != 2 or not ids.numel():
        raise ValueError("Expected a nonempty stream and positive chunk length")
    device = model.emb.weight.device
    state = initial
    logs = []
    cache_bytes = set()
    peak = torch.zeros((), device=device)
    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            logs.append(Monitor(None if state is None else state[i][0]))
            stack.enter_context(patch.object(block.memory, "monitor", logs[-1], create=True))
        for part in ids.to(device).split(chunk, 1):
            logits, state = model.step(part, state)
            tensors, _ = tree_flatten(state)
            cache_bytes.add(sum(t.numel() * t.element_size() for t in tensors))
            current = torch.stack([logits.abs().amax(), *(t.abs().amax() for t in tensors)])
            peak = torch.maximum(peak, current.amax())
    if not torch.isfinite(peak) or len(cache_bytes) != 1:
        raise FloatingPointError("Nonfinite output, nonfinite state, or variable state size")
    layers = [log.summary() for log in logs]
    expected = ids.numel() * model.config.slots * model.heads
    if any(row["updates"] != expected for row in layers):
        raise RuntimeError("Missed a memory update")
    out = {
        "tokens": ids.numel(),
        "input_sha256": sha(ids.cpu()),
        "cache_bytes": cache_bytes.pop(),
        "layers": layers,
        "finite": True,
    }
    for key in (
        "max_abs_slot",
        "max_abs_value",
        "max_envelope_excess",
        "max_scan_residual",
        "max_idle_residual",
        "max_sum_excess",
        "max_untouched_drift",
        "max_accumulated_unit_keep_write",
    ):
        out[key] = max(row[key] for row in layers)
    for key in ("updates", "idle", "erase_only", "unit_keep_positive_write", "untouched", "slots"):
        out[key] = sum(row[key] for row in layers)
    return out, state


@torch.inference_mode()
def synthetic(steps=GAP, chunk=CHUNK):
    """CPU control for prefix, without learned gates. Exact state and value are one."""
    rates = [0.0, 2.0**-27, 2.0**-25, 2.0**-24, 2.0**-20]
    out = {"write": rates, "tokens": steps, "chunk": chunk}
    for dtype, guarded in ((torch.float32, False), (torch.float32, True), (torch.float64, False)):
        u = torch.tensor(rates, dtype=dtype, device="cpu")[None, None]
        keep = 1 - u
        if guarded:
            keep, u = guard_coefficients(keep, u)
        a = keep.expand(1, chunk, -1)
        state = torch.ones_like(u)
        for start in range(0, steps, chunk):
            n = min(steps - start, chunk)
            b = u.expand(1, n, -1).clone()
            b[:, :1].addcmul_(a[:, :1], state)
            state = prefix(a[:, :n], b)[:, -1:].clone()
        key = "guarded_fp32" if guarded else str(dtype)
        out[key] = {"keep": keep.flatten().tolist(), "final": state.flatten().tolist()}
    return out


@torch.inference_mode()
def probe(model, gap=GAP, dense=DENSE, chunk=CHUNK):
    device = model.emb.weight.device
    generator = torch.Generator().manual_seed(1900779)
    data = torch.tensor([[6, 1, 8, 5, 3, 7, 4, 3, 2, 8]])
    markers = torch.full((1, 11), 9, device=device, dtype=torch.long)

    def recall(state):
        logits, _ = model.step(markers, state)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite recall")
        answer = logits[:, 1:].argmax(-1).cpu()
        return {"answer": answer[0].tolist(), "correct": int(answer.eq(data).sum())}

    _, state = model.step(data.to(device))
    short = recall(state)
    blank, state = observe(model, torch.zeros((1, gap), dtype=torch.long), state, chunk)
    long = recall(state)
    varying, _ = observe(model, torch.randint(1, 9, (1, dense), generator=generator), chunk=chunk)
    repeated, _ = observe(model, torch.full((1, dense), 3), chunk=chunk)
    return {
        "chunk": chunk,
        "target": data[0].tolist(),
        "immediate": short,
        "delayed": long,
        "blank": blank,
        "dense": varying,
        "constant": repeated,
    }


def run(root, mode, seed, stage):
    from . import factory

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = factory.load(root, "selective", mode, seed, stage).float().eval().cuda()
    row = {
        "task": "selective",
        "mode": mode,
        "seed": seed,
        "stage": stage,
        "precision": "FP32",
        "weights_sha256": digest(factory.path(root, "selective", mode, seed, stage)),
        "device": torch.cuda.get_device_name(),
        "synthetic": synthetic(),
    }
    row.update(probe(model))
    for block in model.blocks:
        block.memory.guard = True
    row["guarded"] = probe(model)
    dest = root / "eval" / f"selective-{mode}-{seed}" / stage
    dest.mkdir(parents=True, exist_ok=True)
    store(dest / "stability.json", row)
    print(mode, seed, stage, row["immediate"]["correct"], row["delayed"]["correct"], flush=True)


if __name__ == "__main__":
    from . import factory

    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=factory.MODES)
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    parser.add_argument("--stage", choices=("sync", "reuse"), default="sync")
    run(**vars(parser.parse_args()))
