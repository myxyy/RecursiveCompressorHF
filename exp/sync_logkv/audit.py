"""CPU check of training inputs, checkpoints and saved argmax predictions."""
from dataclasses import asdict
from hashlib import sha256
import json
import math

import torch

from .evaluate import CASES
from .stress import PROBES
from .train import BASE, ROOT, batches, build, digest, load


ARMS = {
    "margin": ("base", "control", "gate", "gate-hard", "joint", "joint-off",
               "event", "eventpause", "paused", "controlpause", "eventpause-off",
               "visible", "visible-off", "visible-blind"),
    "contextual": ("base", "control", "joint", "joint-off"),
}
PAUSED = {"eventpause", "paused", "controlpause", "visible"}
STRESSED = PAUSED | {"event", "joint"}


def replay(seed, paused=False):
    """Recompute the digest and the supervision count at every logging step."""
    stream = batches(seed, 32, paused)
    h = sha256()
    tokens = longest = digits = 0
    rows = []
    for step in range(1, 201):
        x, y = next(stream)
        for tensor in (x, y):
            h.update(tensor.numpy().tobytes())
        tokens += x.numel()
        longest = max(longest, x.size(1))
        digits += int(y.ne(0).sum())
        if step == 1 or step % 20 == 0:
            rows.append(dict(step=step, data_sha256=h.hexdigest(), digits=digits,
                             max_length=longest, tokens=tokens))
            digits = 0
    return rows


def checkpoint(root, parent, variant, mode, seed, expected):
    path = root / f"{variant}-{mode}-{seed}" / "final.pt"
    model, meta = load(path)
    events = mode in {"event", "eventpause", "visible"}
    control = mode in {"control", "controlpause"}
    source = build(parent, skip_idle=events, visible=mode == "visible")
    assert meta.get("visible", False) == (mode == "visible")
    assert meta.get("skip_idle", False) == events
    assert meta.get("paused", False) == (mode in PAUSED)
    assert meta == json.loads(path.with_name("config.json").read_text())
    assert (meta["variant"], meta["mode"], meta["seed"]) == (variant, mode, seed)
    assert (meta["batch"], meta["steps"], meta["lr"], meta["gate_lr"]) == (32, 200, .0003, .05)
    assert meta["parent"] == str(parent) and meta["parent_sha256"] == digest(parent)
    assert meta["config"] == asdict(source.config)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    params = dict(model.named_parameters())
    old = dict(source.named_parameters())
    assert params.keys() == old.keys()
    changed = {k for k in params if not torch.equal(params[k], old[k])}
    assert ("transition" in changed) == (not control)
    assert ("signal" in changed) == (mode == "visible")
    assert bool(changed - {"transition"}) == (mode != "gate")
    total = sum(p.numel() for p in source.parameters())
    size = 2 if events else 3
    assert meta["trainable"] == (total - size**2 if control else size**2 if mode == "gate" else total)
    rows = [json.loads(line) for line in path.with_name("train.jsonl").read_text().splitlines()]
    for row, ref in zip(rows, expected, strict=True):
        assert ref.items() <= row.items(), (path, ref["step"])
        assert all(math.isfinite(row[k]) for k in ("ce", "loss", "grad"))
        assert 0 <= row["correct"] <= row["digits"]
        gate = torch.tensor(row["transition"])
        assert gate.shape == (size, size) and ((0 <= gate) & (gate <= 1)).all()
        if control:
            assert not gate.any()
    assert rows[-1] == torch.load(path, map_location="cpu", weights_only=True)["last"]
    assert rows[-1]["transition"] == model.transition.tolist()
    return model, path


def recount(case, x, y, pred):
    """Recover answers from nonblank input digits independently of score_series."""
    assert pred.shape == y.shape == x.shape and len(x) == case.batch
    assert pred.dtype == torch.uint8 and pred.max() < 10
    exact, correct, shift = [], [], []
    all_exact = torch.ones(case.batch, dtype=torch.bool)
    start = 0
    for m, t in zip(case.lengths, case.horizons, strict=True):
        stop = start + t + 2*m
        data = x[:, start:stop-m-1]
        assert ((data >= 0) & (data <= 8)).all() and ((data != 0).sum(1) == m).all()
        assert (x[:, stop-m-1:stop] == 9).all()
        digits = data[data != 0].view(case.batch, m)
        assert not y[:, start:stop-m].any() and torch.equal(digits, y[:, stop-m:stop])
        answer = pred[:, stop-m:stop]
        hits = answer == digits
        all_exact &= hits.all(1)
        exact.append(int(hits.all(1).sum()))
        correct.append(int(hits.sum()))
        shift.append(int((answer[:, :-1] == digits[:, 1:]).sum()))
        start = stop
    assert start == pred.size(1)
    return dict(n=len(x), requests=len(exact), all_exact=int(all_exact.sum()), exact=exact,
                correct=correct, shift=shift, total_digits=int(y.ne(0).sum()))


def evaluation(root, variant, mode, seed, weights, examples):
    folder = root / "eval" / f"{variant}-{mode}-{seed}"
    summary = json.loads((folder / "summary.json").read_text())
    source, _, override = mode.partition("-")
    model, path = weights[source]
    assert (summary["variant"], summary["mode"], summary["seed"]) == (variant, mode, seed)
    assert (summary["chunk"], summary["batch_size"]) == (512, 32)
    assert (summary["path"], summary["weights_sha256"]) == (str(path), digest(path))
    gate = model.transition
    if override == "off":
        gate = torch.zeros_like(gate)
    elif override == "hard":
        gate = (gate >= .5).float()
    assert gate.tolist() == summary["transition"]
    velocity = model.velocities(model.pre(model.emb.weight))
    torch.testing.assert_close(velocity, torch.tensor(summary["velocity"]), atol=1e-6, rtol=1e-5)
    file = folder / "predictions.pt"
    assert digest(file) == summary["predictions_sha256"]
    pred = torch.load(file, map_location="cpu", weights_only=True)
    assert pred.keys() == summary["rows"].keys() == CASES.keys()
    assert summary["cases"] == {key: asdict(case) for key, case in CASES.items()}
    for name, case in CASES.items():
        row = recount(case, *examples[name], pred[name])
        assert row == summary["rows"][name], (folder, name)


def stress_gold(case):
    """Derive each answer from input symbols and verify the requested marker positions."""
    x, targets, indices = case.examples()
    gold, offsets = [], []
    start = 0
    for take, at, gap in case.turns:
        first = start + case.length + case.horizon - 1
        end = first + 1 + take + gap
        data = x[:, start:first]
        assert ((data >= 0) & (data <= 8)).all() and ((data != 0).sum(1) == case.length).all()
        gold.append(data[data != 0].view(case.batch, case.length)[:, :take])
        prompt = x[:, first:end]
        assert (prompt[:, :1+at] == 9).all() and not prompt[:, 1+at:1+at+gap].any()
        assert (prompt[:, 1+at+gap:] == 9).all()
        offsets.append(first + prompt[0].nonzero().flatten()[1:])
        start = end
    assert start == x.size(1)
    assert torch.equal(torch.cat(offsets), indices)
    assert torch.equal(torch.cat(gold, 1), targets)
    return gold


def stress_evaluation(root, path, gold):
    folder = root / "stress" / path.parent.name
    summary = json.loads((folder / "summary.json").read_text())
    assert (summary["chunk"], summary["batch_size"]) == (509, 32)
    assert (summary["path"], summary["weights_sha256"]) == (str(path), digest(path))
    file = folder / "answers.pt"
    assert digest(file) == summary["answers_sha256"]
    answers = torch.load(file, map_location="cpu", weights_only=True)
    assert answers.keys() == summary["rows"].keys() == PROBES.keys()
    assert summary["cases"] == json.loads(json.dumps({k: asdict(v) for k, v in PROBES.items()}))
    for name, case in PROBES.items():
        pred = answers[name]
        assert pred.dtype == torch.uint8 and pred.max() < 10
        assert pred.shape == (case.batch, sum(t[0] for t in case.turns))
        start = correct = 0
        by_turn = []
        all_exact = torch.ones(case.batch, dtype=torch.bool)
        for target in gold[name]:
            stop = start + target.size(1)
            match = pred[:, start:stop] == target
            correct += int(match.sum())
            by_turn.append(int(match.all(1).sum()))
            all_exact &= match.all(1)
            start = stop
        row = dict(n=case.batch, all_exact=int(all_exact.sum()), by_turn=by_turn,
                   correct=correct, digits=pred.numel())
        assert row == summary["rows"][name], (folder, name)


@torch.inference_mode()
def audit(root=ROOT, parents=BASE):
    if not __debug__:
        raise RuntimeError("Enable assertions to audit the study")
    torch.set_num_threads(1)
    examples = {k: v.examples() for k, v in CASES.items()}
    gold = {k: stress_gold(case) for k, case in PROBES.items()}
    hashes, paused_hashes = {}, {}
    trained = evaluated = stressed = 0
    for seed in range(4):
        expected = replay(seed)
        paused = replay(seed, True)
        assert [r["digits"] for r in expected] == [r["digits"] for r in paused]
        hashes[seed] = expected[-1]["data_sha256"]
        paused_hashes[seed] = paused[-1]["data_sha256"]
        for variant, modes in ARMS.items():
            parent = parents / f"selective-{variant}-{seed}" / "final.pt"
            meta = torch.load(parent, map_location="cpu", weights_only=True)["meta"]
            assert (meta["variant"], meta["seed"], meta["task"]) == (variant, seed, "selective")
            weights = {"base": (build(parent), parent)}
            for mode in modes:
                if "-" not in mode and mode != "base":
                    logs = paused if mode in PAUSED else expected
                    weights[mode] = checkpoint(root, parent, variant, mode, seed, logs)
                    trained += 1
                evaluation(root, variant, mode, seed, weights, examples)
                evaluated += 1
                if mode in STRESSED:
                    stress_evaluation(root, weights[mode][1], gold)
                    stressed += 1
    stress = dict(evaluations=stressed, cells=stressed * len(PROBES), cases=list(PROBES),
                  digits=stressed * sum(t.numel() for turns in gold.values() for t in turns),
                  requests=stressed * sum(c.batch * len(c.turns) for c in PROBES.values()),
                  streams=stressed * sum(c.batch for c in PROBES.values()))
    return dict(training_runs=trained, training_sha256=hashes, paused_sha256=paused_hashes,
                evaluations=evaluated, stress=stress,
                cells=evaluated * len(CASES), cases=list(CASES),
                digits=evaluated * sum(int(y.ne(0).sum()) for _, y in examples.values()),
                requests=evaluated * sum(c.batch * len(c.lengths) for c in CASES.values()),
                streams=evaluated * sum(c.batch for c in CASES.values()))


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
