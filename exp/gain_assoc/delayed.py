"""Fork SET/GET training after 1,200 updates with both motion gains held at one."""

import argparse
import fcntl
import json
import random
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from exp.ablate_logkv.report import checkpoint
from exp.multihead_assoc.audit import read
from exp.multihead_assoc.evaluate import store
from exp.overwrite_assoc import audit as paired
from exp.sync_logkv.train import digest

from . import audit, evaluate, factory, train
from .replicates import _save

FORK = 1200
STEPS = 1600
BRANCHES = ("fixed", "delayed")


def path(root, seed, branch):
    return factory.path(Path(root) / "delayed" / branch, "dialogue", "both", seed, "phase")


def _reference(root, seed):
    """Check the common initialization and the historical logged training batches."""
    old = factory.previous
    parent = old.path(old.ROOT, "dialogue", "d4", seed, "phase").parent
    control, _, reference = checkpoint(parent)
    assert (control["task"], control["seed"], control["steps"]) == ("dialogue", seed, STEPS)
    model, initial = factory.make("dialogue", "both", seed)
    audit._initial("dialogue", "both", seed, {"init": initial}, control)
    original = factory.path(root, "dialogue", "both", seed, "phase")
    if (original.parent / "config.json").is_file():
        assert read(original.parent / "config.json")["init"] == initial
    if original.is_file():
        _, _, logs = checkpoint(original.parent)
        paired._check_log(logs, reference, "dialogue", False, STEPS)
    identity = {
        "task": "dialogue",
        "mode": "both",
        "seed": seed,
        "stage": "phase",
        "init": initial,
        "shared_init": control["init"],
        "reference": str(parent),
        "parameters": sum(p.numel() for p in model.parameters()),
        "config": asdict(model.config),
        "depth": model.depth,
        "fork_step": FORK,
        "schedule_steps": STEPS,
    }
    return identity, reference


def _rng(device):
    kind, state, index, normal, saved = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, state.tolist(), index, normal, saved),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
    }


def _restore_rng(saved, device):
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["cpu"])
    if device == "cuda":
        torch.cuda.set_rng_state(saved["cuda"])


def _check_fork(saved):
    """AdamW has no moments for gains until the trainable branch reaches step 1,201."""
    body, gains = saved["optimizer"]["param_groups"]
    state = saved["optimizer"]["state"]
    assert len(gains["params"]) == 8 and gains["weight_decay"] == 0
    assert set(body["params"]) == state.keys() and not state.keys() & set(gains["params"])
    assert all(int(v["step"]) == FORK for v in state.values())
    assert saved["last"]["step"] == len_steps(saved["meta"]["branch"]) == FORK
    assert saved["rng"]["cpu"].numel() > 0
    if saved["meta"]["device"] == "cuda":
        assert saved["rng"]["cuda"].numel() > 0


def len_steps(branch):
    return FORK if branch == "fork" else STEPS


def _fit(root, seed, branch, identity, reference, device="cuda"):
    output = path(root, seed, branch)
    output.parent.mkdir(parents=True, exist_ok=True)
    model, initial = factory.make("dialogue", "both", seed)
    assert initial == identity["init"]
    model.to(device).train()
    for name, parameter in model.named_parameters():
        if name.endswith("_gain"):
            parameter.requires_grad_(branch == "delayed")
    optimizer = train.optimizer(model, sync=False)
    log = []
    fork_hash = None
    if branch != "fork":
        fork = path(root, seed, "fork")
        fork_hash = digest(fork)
        saved = torch.load(fork, map_location="cpu", weights_only=True)
        assert all(saved["meta"][k] == v for k, v in identity.items())
        _check_fork(saved)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        log = list(saved["log"])
    steps = len_steps(branch)
    metadata = dict(
        identity,
        branch=branch,
        steps=steps,
        device=device,
        fork_sha256=fork_hash,
        torch=str(torch.__version__),
        gain_updates=STEPS - FORK if branch == "delayed" else 0,
    )
    data = train.batches("dialogue", seed, "phase", {})
    expected = {r["step"]: r for r in reference if r["step"] <= steps}
    stream = sha256()
    tokens = count = correct = 0
    begin = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(1, steps + 1):
        if i == FORK + 1:
            _restore_rng(saved["rng"], device)
        x, y = next(data)
        for t in x, y:
            stream.update(t.numpy().tobytes())
        tokens += x.numel()
        # Replay the exact initial segment to restore the data iterator and hash.
        # Only the two post-fork segments load Adam state from disk.
        if i <= FORK and branch != "fork":
            if i in expected:
                old = expected.pop(i)
                assert (stream.hexdigest(), tokens) == (old["data_sha256"], old["tokens"])
            continue
        (rate,) = train.rates(i, STEPS, False)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        loss, ce, n, hits = train.accumulate(model, "dialogue", x, y, len(x), device=device)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        model.project_gains()
        count += n
        correct += hits
        if i not in expected:
            continue
        row = {
            "step": i,
            "tokens": tokens,
            "count": count,
            "correct": correct,
            "data_sha256": stream.hexdigest(),
            "ce": float(ce),
            "loss": float(loss),
            "grad": float(grad),
            "split_steps": 0,
            "peak": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
            "seconds": time.monotonic() - begin,
            "gains": factory.gains(model),
            "lr": rate,
        }
        old = expected.pop(i)
        assert all(row[k] == old[k] for k in ("tokens", "count", "data_sha256", "split_steps"))
        log.append(row)
        print("fit", seed, branch, i, row["ce"], flush=True)
        count = correct = 0
    assert not expected and log[-1]["step"] == steps
    record = {"meta": metadata, "model": model.state_dict(), "last": log[-1]}
    if branch == "fork":
        record.update(log=log, optimizer=optimizer.state_dict(), rng=_rng(device))
        _check_fork(record)
    store(output.parent / "config.json", metadata)
    (output.parent / "train.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in log)
    )
    _save(output, record)


def _check(root, seed, branch, identity, reference):
    weights = path(root, seed, branch)
    meta, state, logs = checkpoint(weights.parent)
    assert all(meta[k] == v for k, v in identity.items())
    assert (meta["branch"], meta["steps"]) == (branch, len_steps(branch))
    assert meta["gain_updates"] == (STEPS - FORK if branch == "delayed" else 0)
    model = factory._model("dialogue", "both")
    model.load_state_dict(state)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    prior = [r for r in reference if r["step"] <= meta["steps"]]
    paired._check_log(logs, prior, "dialogue", False, meta["steps"])
    assert factory.gains(model) == logs[-1]["gains"]
    for row in logs:
        assert row["lr"] == train.rates(row["step"], STEPS, False)[0]
        audit._check_gains(row["gains"], "both")
        if row["step"] <= FORK or branch == "fixed":
            assert all(torch.tensor(g).eq(1).all() for g in row["gains"].values())
    if branch == "fork":
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        _check_fork(saved)
        assert saved["log"] == logs and meta["fork_sha256"] is None
    else:
        fork = path(root, seed, "fork")
        assert meta["fork_sha256"] == digest(fork)
        prefix = [r for r in logs if r["step"] <= FORK]
        assert prefix == torch.load(fork, map_location="cpu", weights_only=True)["log"]
    last = logs[-1]
    return dict(
        meta,
        checks=len(logs),
        weights_sha256=digest(weights),
        tokens=last["tokens"],
        data_sha256=last["data_sha256"],
        last_ce=last["ce"],
        gains=last["gains"],
        fork_data_sha256=next(r["data_sha256"] for r in logs if r["step"] == FORK),
    )


def verify(root, seed):
    """Return both branches after checking the fork, historical digests and gold counts."""
    if not __debug__:
        raise RuntimeError("Enable assertions for verification")
    identity, reference = _reference(root, seed)
    _check(root, seed, "fork", identity, reference)
    _, data = evaluate.transfer.examples("dialogue")
    rows = {}
    for branch in BRANCHES:
        record = _check(root, seed, branch, identity, reference)
        result = read(path(root, seed, branch).parent / "result.json")
        assert all(result[k] == v for k, v in record.items()) and result["data"] == data
        evaluate.verify_gold("dialogue", result)
        rows[branch] = result
    return rows


def run(root, seed):
    if not __debug__:
        raise RuntimeError("Enable assertions for this experiment")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    directory = Path(root) / "delayed"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"seed-{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity, reference = _reference(root, seed)
        for branch in ("fork", *BRANCHES):
            weights = path(root, seed, branch)
            if not weights.is_file():
                _fit(root, seed, branch, identity, reference)
            row = _check(root, seed, branch, identity, reference)
            result = weights.parent / "result.json"
            if branch != "fork" and not result.is_file():
                torch.set_float32_matmul_precision("highest")
                model = factory.load(directory / branch, "dialogue", "both", seed).cuda()
                with torch.inference_mode():
                    row.update(
                        evaluate._measure(model, weights.parent, "dialogue", generation=False)
                    )
                store(result, row)
                del model
                torch.set_float32_matmul_precision("high")
        return verify(root, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=range(4))
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    run(**vars(parser.parse_args()))
