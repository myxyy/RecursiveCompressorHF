"""Extra paired MiniPile seeds, with restartable training and CPU verification."""

import argparse
import fcntl
import json
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

from exp.ablate_logkv.report import checkpoint
from exp.multihead_assoc.audit import read, verify_bytes
from exp.multihead_assoc.evaluate import store
from exp.overwrite_assoc import audit as paired
from exp.overwrite_assoc import factory as baseline
from exp.stacked_assoc import train as stack
from exp.standalone_assoc import bytes_data, bytes_eval
from exp.standalone_assoc.train import BYTE_STEPS, byte_batches
from exp.sync_logkv.train import digest

from . import audit, factory, intervene, train

SEEDS = range(2, 8)
MODES = (*factory.MODES, "control", "motion", "hybrid")


def _stream(pool, seed):
    """Hash the same int64 input and shifted target bytes as the earlier fits."""
    data, labels = sha256(), sha256()
    targets = tokens = 0
    for step, (x, y) in enumerate(byte_batches(pool, seed), 1):
        assert x.shape == y.shape == (16, 256) and y.min() >= 0
        tokens += x.numel()
        targets += y.numel()
        for t in x, y:
            data.update(t.numpy().tobytes())
        labels.update(y.numpy().tobytes())
        record = None
        if step == 1 or step % 100 == 0 or step == BYTE_STEPS:
            record = {
                "step": step,
                "tokens": tokens,
                "count": targets,
                "data_sha256": data.hexdigest(),
                "labels_sha256": labels.hexdigest(),
                "split_steps": 0,
            }
            targets = 0
        yield step, x, y, record


def _make(mode, seed, info):
    maker = factory if mode in factory.MODES else baseline
    model, initial = maker.make("bytes", mode, seed)
    common, common_hash = factory.previous.make("bytes", "d4", seed)
    state = model.state_dict()
    for k, v in common.state_dict().items():
        assert torch.equal(v, state[k]), k
    assert model.depth == model.heads == 4
    return model, {
        "task": "bytes",
        "stage": "phase",
        "mode": mode,
        "seed": seed,
        "init": initial,
        "shared_init": common_hash,
        "config": asdict(model.config),
        "data": info,
        "depth": model.depth,
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": BYTE_STEPS,
    }


def _save(path, record):
    tmp = path.with_suffix(".tmp")
    torch.save(record, tmp)
    tmp.replace(path)


def _fit(folder, mode, seed, pool, info, device="cuda"):
    """Commit optimizer state at log boundaries. Inputs are replayed on restart."""
    model, meta = _make(mode, seed, info)
    gains = mode in factory.MODES
    model.to(device).train()
    optimizer = (train if gains else stack).optimizer(model, sync=False)
    progress = folder / "progress.pt"
    log = []
    if progress.is_file():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        assert saved["meta"] == meta
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        log = saved["log"]
    start = time.monotonic()
    resumed = log[-1]["step"] if log else 0
    elapsed = log[-1]["seconds"] if log else 0.0
    prior = {r["step"]: r for r in log}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    hits = count = 0
    for step, x, y, record in _stream(pool, seed):
        if step <= resumed:
            if record:
                row = prior.pop(step)
                assert all(row[k] == v for k, v in record.items())
            continue
        (rate,) = stack.rates(step, BYTE_STEPS, False)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        loss, ce, n, correct = stack.accumulate(model, "bytes", x, y, len(x), device=device)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if gains:
            model.project_gains()
        hits += correct
        count += n
        if record is None:
            continue
        assert record["count"] == count
        record.update(
            ce=float(ce),
            loss=float(loss),
            grad=float(grad),
            correct=hits,
            seconds=elapsed + time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
            gains=factory.gains(model) if gains else None,
        )
        log.append(record)
        print("fit", seed, mode, step, record["ce"], flush=True)
        hits = count = 0
        if step < BYTE_STEPS:
            _save(
                progress,
                {
                    "meta": meta,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "log": log,
                },
            )
    assert not prior and log[-1]["step"] == BYTE_STEPS
    meta.update(
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device == "cuda" else device,
    )
    store(folder / "config.json", meta)
    (folder / "train.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in log)
    )
    _save(folder / "final.pt", {"meta": meta, "model": model.state_dict(), "last": log[-1]})
    progress.unlink(missing_ok=True)


def _weights(folder, mode, seed, info, reference):
    """Check saved initialization, every batch digest, final weights and gains."""
    model, expected = _make(mode, seed, info)
    meta, state, log = checkpoint(folder)
    assert all(meta[k] == v for k, v in expected.items())
    paired._check_log(log, reference, "bytes", False, BYTE_STEPS)
    model.load_state_dict(state)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    if mode in factory.MODES:
        for r in log:
            audit._check_gains(r["gains"], mode)
        assert log[-1]["gains"] == factory.gains(model)
    else:
        assert all(r["gains"] is None for r in log)
    last = log[-1]
    identity = {
        "task": "bytes",
        "stage": "phase",
        "mode": mode,
        "seed": seed,
        "parameters": meta["parameters"],
        "data": info,
        "init": meta["init"],
        "shared_init": meta["shared_init"],
        "weights_sha256": digest(folder / "final.pt"),
        "checks": len(log),
        "steps": last["step"],
        "data_sha256": last["data_sha256"],
        "labels_sha256": last["labels_sha256"],
        "tokens": last["tokens"],
        "last_ce": last["ce"],
        "gains": last["gains"],
    }
    return model.eval(), state, identity


@torch.inference_mode()
def _score(folder, mode, seed, info, valid, reference, compute):
    model, state, identity = _weights(folder, mode, seed, info, reference)
    settings = intervene.settings(mode) if mode in factory.MODES else ()
    result = {}
    for setting in (None, *settings):
        record = identity.copy()
        if setting:
            model.cpu().load_state_dict(state)
            intervene.apply(model, setting)
            record.update(setting=setting, before=identity["gains"], after=factory.gains(model))
        path = folder / f"{setting or 'result'}.json"
        if compute and not path.is_file():
            record["bytes"] = bytes_eval.evaluate(model, valid, "cuda")
            verify_bytes(record, info)
            store(path, record)
            print(
                "score", seed, mode, setting, record["bytes"]["carry"]["0-2048"]["bpb"], flush=True
            )
        else:
            saved = read(path)
            assert all(saved[k] == v for k, v in record.items()), path
            verify_bytes(saved, info)
            record = saved
        if setting:
            result.setdefault("interventions", {})[setting] = record
        else:
            result = record
    return result


def _collect(root, seed, compute):
    if not __debug__:
        raise RuntimeError("Enable assertions for paired validation")
    if seed not in SEEDS:
        raise ValueError(seed)
    torch.set_num_threads(1)
    pool, valid, info = bytes_data.load()
    reference = [r for _, _, _, r in _stream(pool, seed) if r]
    results = {}
    for mode in MODES:
        folder = Path(root) / "replicates" / f"bytes-{mode}-{seed}" / "phase"
        if compute:
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "final.pt").is_file():
                _fit(folder, mode, seed, pool, info)
        results[mode] = _score(folder, mode, seed, info, valid, reference, compute)
    return results


def verify(root, seed):
    """Rebuild the paired training digests and verify all validation scores on CPU."""
    return _collect(root, seed, compute=False)


def run(root, seed):
    """One GPU per seed. Re-running this command resumes unfinished work."""
    torch.set_float32_matmul_precision("high")
    directory = Path(root) / "replicates"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"seed-{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _collect(root, seed, compute=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    run(**vars(parser.parse_args()))
