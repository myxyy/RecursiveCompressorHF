"""Verify initialization, training data, final weights, transcripts and slot summaries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import median

import torch

from . import dialogue, selective
from .train import make, STEPS, VARIANTS, PAIRED, TASKS, batches, save, SoftConfig

PRIMARY = tuple(k for k in VARIANTS if k not in PAIRED)
RUNS = [(t, v, s) for t in TASKS for v in VARIANTS
        if t == "dialogue" or v in PRIMARY
        for s in range(4 if v.startswith("tied4") else 2)]


def replay(task, seed):
    stream = batches("dialogue" if task == "dialogue" else "selective-copying", seed)
    digest = hashlib.sha256()
    tokens = longest = 0
    for _ in range(STEPS):
        x, y = next(stream)
        tokens += x.numel()
        longest = max(longest, x.shape[1])
        for z in (x, y):
            digest.update(z.numpy().tobytes())
    assert longest <= 2048
    return dict(data_sha256=digest.hexdigest(), tokens=tokens, max_len=longest)


def check(run, task, variant, seed, pilot=False):
    checkpoint = run / "final.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta, last = saved["meta"], saved["last"]
    assert meta == json.loads((run / "config.json").read_text())
    assert last == json.loads((run / "train.jsonl").read_text().splitlines()[-1])
    assert (meta["task"], meta["variant"], meta["seed"]) == (task, variant, seed)
    assert last["step"] == meta["steps"] == STEPS
    model, shared = make(task, variant, seed, pilot_residual=pilot)
    assert model.config == SoftConfig(**meta["config"])
    assert shared == meta["shared_init"]
    assert sum(p.numel() for p in model.parameters()) == meta["parameters"]
    # Check shared tensors, including read weight rows when tying projections.
    base, _ = make(task, "context", seed)
    base_params = dict(base.named_parameters())
    for name, p in model.named_parameters():
        if name == "key.weight":
            continue
        ref = base_params[name]
        if name == "query.weight":
            ref = ref[-len(p):]
        assert torch.equal(ref, p), (name, variant)
    model.load_state_dict(saved["model"], strict=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    info = json.loads((run / task / "summary.json").read_text())
    assert info["train"] == meta
    record = dict(meta=meta, last=last, checkpoint_sha256=info["checkpoint_sha256"])
    if task == "selective":
        result = selective.audit(run)
        address = result["address"]
        slots = model.config.topk or model.config.slots
        assert 0 < address["mean_write_slots"] <= slots
        assert address["n"] == 256 and address["T"] == 8192
        assert address["mean_write_slots"] >= slots - 0.01
        record["raw_sha256"] = info["raw_sha256"]
    else:
        result = dialogue.audit(run)
        diag = json.loads((run / "diagnostics.json").read_text())
        assert diag["checkpoint_sha256"] == record["checkpoint_sha256"]
        assert diag["replay_997"]["response_tokens"] == result["feedback"]["free"]["response_tokens"]
        assert result["stress"]["questions"] == 128 and result["get_count"] == 4131
        held = diag.pop("held")
        assert len(held) == 128
        assert all(0 <= r["survival"] <= 1 for r in held)
        with (run / "dialogue/stress.jsonl").open() as src:
            labels = [r["correct"] for r in map(json.loads, src) if r["turn"] >= 5516]
        assert sum(labels) == result["stress"]["correct"] and len(labels) == len(held)
        grouped = {}
        for correct in (True, False):
            subset = [r for r, ok in zip(held, labels) if ok == correct]
            if subset:
                grouped["correct" if correct else "incorrect"] = dict(n=len(subset), **{
                    k: median(x[k] for x in subset) for k in ("survival", "strength", "read", "later_writes")})
        diag["dominant_slot"] = dict(
            n=len(held), unmodified=sum(r["later_writes"] == 0 for r in held),
            median_survival=median(r["survival"] for r in held), medians=grouped,
            matching_read=sum(r["same"] for r in held),
            mean_write=sum(r["strength"] for r in held)/len(held))
        record["diagnostics"] = diag
    record["result"] = result
    return record


def verify_job(args):
    root, task, variant, seed = args
    name = f"{task}-{variant}-{seed}"
    verified = json.loads((root/f"inputs-{task}-{seed}.json").read_text())
    assert set(verified) == {"data_sha256", "tokens", "max_len"}
    item = check(root/name, task, variant, seed)
    assert all(item["last"][k] == v for k, v in verified.items())
    print(name, "passed", flush=True)
    return name, item


def collect(root, destination, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = dict(pool.map(verify_job, [(root, *job) for job in RUNS]))
    assert len(runs) == len(RUNS)
    destination.mkdir(exist_ok=True, parents=True)
    save(destination/"audit.json", dict(steps=STEPS, replayed=True, runs=runs))


def pilot_results(root, destination, archive):
    """Pair the earlier token/context pilot with the three new write/read configurations."""
    results = {}
    for seed in range(2):
        verified = json.loads((root/f"inputs-selective-{seed}.json").read_text())
        for name in ("token", "context"):
            folder = archive / f"{name}-{seed}"
            old = json.loads((folder/"result.json").read_text())
            saved = torch.load(folder/"final.pt", map_location="cpu", weights_only=True)
            assert (saved["mode"], saved["seed"]) == (name, seed)
            assert old["model_sha"] == selective.sha(folder/"final.pt")
            assert old["archive_sha"] == selective.sha(selective.ARCHIVE)
            assert saved["train"]["step"] == STEPS and saved["train"]["train_sha"] == verified["data_sha256"]
            model, _ = make("selective", name, seed, True)
            model.load_state_dict(saved["model"], strict=True)
            rows = []
            for t in selective.HORIZONS:
                z, y, positions = torch.load(folder/f"{t}-0.pt", map_location="cpu", weights_only=True)
                want_y, want_positions = selective.archived()[t]
                assert torch.equal(y, want_y) and torch.equal(positions, want_positions)
                assert torch.isfinite(z).all() and z.shape == (*y.shape, 10)
                hit = z.argmax(-1).eq(y)
                row = dict(T=t, n=len(y), exact=int(hit.all(-1).sum()), digits=int(hit.sum()),
                           bypos=hit.sum(0).tolist())
                prior = next(item for item in old["rows"] if item["T"] == t and not item["disabled"])
                assert all(row[k] == prior[k] for k in row)
                rows.append(row)
            results[folder.name] = dict(rows=rows, checkpoint_sha256=old["model_sha"], previous=True)
        for name in ("top4", "dynamic", "both"):
            folder = root/"pilot"/f"selective-{name}-{seed}"
            rec = check(folder, "selective", name, seed, pilot=True)
            assert all(rec["last"][k] == v for k, v in verified.items())
            results[f"{name}-{seed}"] = dict(**rec["result"], checkpoint_sha256=rec["checkpoint_sha256"],
                                            previous=False)
    destination.mkdir(exist_ok=True, parents=True)
    save(destination/"pilot.json", dict(runs=results))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--collect", type=Path)
    phase.add_argument("--replay", nargs=2, metavar=("TASK", "SEED"))
    phase.add_argument("--pilot", nargs=2, type=Path, metavar=("DESTINATION", "ARCHIVE"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.replay:
        task, seed = args.replay
        assert task in TASKS
        save(args.root/f"inputs-{task}-{seed}.json", replay(task, int(seed)))
    elif args.pilot:
        pilot_results(args.root, *args.pilot)
    else:
        collect(args.root, args.collect, args.workers)
