"""Branch the copy training stream from one checkpoint, including Adam moments."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch

from exp.multihead_assoc.audit import read
from exp.multihead_assoc.evaluate import store
from exp.sync_logkv.train import digest

from . import evaluate, factory, reuse, train


def fit(model, opt, seed, start, end, joined):
    # Hash the original prefix too, so both children can be checked against
    # the entire input/target stream, without continuing a SHA object on disk.
    source = reuse.batches(seed) if joined else reuse.paused_batches(seed, reuse.ROWS, paused=True)
    for block in model.blocks:
        block.memory.aux_rows = reuse.ROWS if joined else None
    stream = sha256()
    records = []
    for step in range(1, end + 1):
        x, y = next(source)
        for tensor in (x, y):
            stream.update(tensor.numpy().tobytes())
        if step <= start:
            continue
        for group, rate in zip(opt.param_groups, train.rates(step, reuse.STEPS, True), strict=True):
            group["lr"] = rate
        opt.zero_grad(set_to_none=True)
        loss, ce, n, correct = train.accumulate(model, "selective", x, y, len(x))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for b in model.blocks:
                b.memory.transition.clamp_(0.0, 1.0)
        if step == 1 or step % 20 == 0:
            records.append(
                {
                    "step": step,
                    "data_sha256": stream.hexdigest(),
                    "shape": list(x.shape),
                    "loss": float(loss),
                    "ce": float(ce),
                    "grad": float(norm),
                    "correct": correct,
                    "count": n,
                }
            )
    return records


@torch.inference_mode()
def paired_score(model, folder):
    answers, scores = {}, {}
    for name in ("many", "mixed"):
        case = evaluate.CASES[name]
        x, y, pos, chunk = evaluate.examples(name, case)
        guesses = []
        for batch in x.split(16):
            cache, parts = None, []
            for tokens in batch.split(chunk, 1):
                logits, cache = model.step(tokens.cuda(), cache)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite answers")
                parts.append(logits.argmax(-1).byte().cpu())
            guesses.append(torch.cat(parts, 1)[:, pos])
        answers[name] = torch.cat(guesses)
        scores[name] = evaluate.copy_eval._score(case, x, y, pos, chunk, answers[name])
    path = folder / "answers.pt"
    torch.save(answers, path)
    return {"scores": scores, "answers_sha256": digest(path)}


def experiment(root, mode, seed):
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    directory = root / "fork" / f"{mode}-{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    common = directory / "common.pt"
    parent = factory.path(root, "selective", mode, seed, "phase")
    state = torch.load(parent, map_location="cpu", weights_only=True)["model"]
    model = factory.to_sync(mode, state).train().cuda()
    opt = train.optimizer(model, True)
    history = fit(model, opt, seed, 0, reuse.WARMUP, False)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "cpu": torch.get_rng_state(),
            "gpu": torch.cuda.get_rng_state(),
        },
        common,
    )
    del model, opt
    result = {
        "mode": mode,
        "seed": seed,
        "device": torch.cuda.get_device_name(),
        "parent_sha256": digest(parent),
        "common_sha256": digest(common),
        "shared": history,
    }
    for stage in ("sync", "reuse"):
        folder = directory / stage
        folder.mkdir()
        model = factory.to_sync(mode, state).train().cuda()
        opt = train.optimizer(model, True)
        obj = torch.load(common, map_location="cpu", weights_only=True)
        model.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
        torch.set_rng_state(obj["cpu"])
        torch.cuda.set_rng_state(obj["gpu"])
        history = fit(model, opt, seed, reuse.WARMUP, reuse.STEPS, stage == "reuse")
        torch.save(model.state_dict(), folder / "final.pt")
        row = paired_score(model.eval(), folder)
        row.update(history=history, weights_sha256=digest(folder / "final.pt"))
        result[stage] = row
        print(
            mode,
            seed,
            stage,
            row["scores"]["many"]["all_exact"],
            row["scores"]["mixed"]["all_exact"],
            flush=True,
        )
        del model, opt
    store(directory / "result.json", result)


def verify(root, dest):
    torch.set_num_threads(1)
    doc = {}
    for seed in (0, 1):
        schedules = reuse.audit(seed)
        for mode in factory.PAIRED:
            name = f"{mode}-{seed}"
            directory = root / "fork" / name
            row = read(directory / "result.json")
            assert row["common_sha256"] == digest(directory / "common.pt")
            assert row["parent_sha256"] == digest(factory.path(root, "selective", mode, seed, "phase"))
            assert row["seed"] == seed and row["mode"] == mode
            obj = torch.load(directory / "common.pt", weights_only=True, map_location="cpu")
            states = obj["optimizer"]["state"]
            assert len(states) and all(float(s["step"]) == 60 for s in states.values())
            for stage in ("sync", "reuse"):
                entry = row[stage]
                folder = directory / stage
                assert entry["weights_sha256"] == digest(folder / "final.pt")
                assert entry["answers_sha256"] == digest(folder / "answers.pt")
                answers = torch.load(folder / "answers.pt", map_location="cpu", weights_only=True)
                for key in ("many", "mixed"):
                    c = evaluate.CASES[key]
                    score = evaluate.copy_eval._score(c, *evaluate.examples(key, c), answers[key])
                    assert score == entry["scores"][key]
                for a, b in zip(row["shared"] + entry["history"], schedules[stage]["log"], strict=True):
                    assert a["step"] == b["step"] and a["data_sha256"] == b["data_sha256"]
                    assert a["shape"][0] == (8 if stage == "reuse" and a["step"] > 60 else 32)
            doc[name] = row
    store(dest / "fork.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", choices=factory.PAIRED, nargs="+", default=factory.PAIRED)
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.verify:
        verify(args.root, args.verify)
    else:
        for mode in args.modes:
            for seed in (0, 1):
                experiment(args.root, mode, seed)
