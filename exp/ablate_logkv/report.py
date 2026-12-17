"""CPU audit of the paired backbone study. Recount saved predictions from input digits."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from exp.sync_logkv import train as adapt
from .evaluate import BATCH, CHUNK, CUTS, TRAINED, cases_for, examples, get_model
from .train import ROOT, make, sync


def read(path):
    return json.loads(path.read_text())


def checkpoint(run):
    obj = torch.load(run/"final.pt", weights_only=True, map_location="cpu")
    meta = read(run/"config.json")
    log = [json.loads(line) for line in (run/"train.jsonl").read_text().splitlines()]
    assert meta == obj["meta"] and log[-1] == obj["last"], run
    assert log[-1]["step"] == meta["steps"]
    return meta, obj["model"], log


def references(seed):
    phase = adapt.BASE / f"selective-contextual-{seed}"
    full = adapt.ROOT / f"margin-visible-{seed}"
    a, state, pre = checkpoint(phase)
    b, _, tune = checkpoint(full)
    margin = adapt.BASE / f"selective-margin-{seed}" / "final.pt"
    assert a["seed"] == b["seed"] == seed and a["task"] == "selective"
    assert a["variant"] == "contextual" and b["variant"] == "margin" and b["mode"] == "visible"
    assert a["steps"] == 1600 and b["steps"] == 200
    assert b["parent"] == str(margin) and b["parent_sha256"] == adapt.digest(margin)
    weights = torch.load(margin, weights_only=True, map_location="cpu")["model"]
    assert weights.keys() == state.keys() and all(torch.equal(v, state[k]) for k,v in weights.items())
    return ((phase, a, pre), (full, b, tune))


def training(root, mode, seed, refs):
    """Check both stages and every logged input digest against the paired experiment."""
    run = root / f"selective-{mode}-{seed}"
    source, shared = make(mode, seed)
    original, _ = make("full", seed)
    baseline = dict(original.named_parameters())
    assert all(torch.equal(v, baseline[k]) for k, v in source.named_parameters())
    assert shared == refs[0][1]["shared_init"]
    assert sha256(source.addr.detach().numpy().tobytes()).hexdigest() == refs[0][1]["address_init"]
    facts = {}
    for stage, (parent, info, reference) in zip(("phase", "sync"), refs, strict=True):
        path = run/stage
        meta, state, logs = checkpoint(path)
        assert meta["task"] == "selective" and meta["seed"] == seed
        assert meta["mode"] == mode and meta["stage"] == stage and meta["reference"] == str(parent)
        # Early contextual checkpoints predate the optional inference switches.
        # Apply the same dataclass defaults used by the original checkpoint reader.
        assert meta["init"] == shared and meta["config"] == asdict(source.config)
        assert source.config == type(source.config)(**info["config"])
        assert meta["steps"] == info["steps"]
        assert meta["parameters"] == sum(p.numel() for p in source.parameters())
        expected_steps = [1] + list(range(100,1601,100) if stage=="phase" else range(20,201,20))
        assert [r["step"] for r in logs] == expected_steps
        for row, ref in zip(logs, reference, strict=True):
            assert all(row[k] == ref[k] for k in ("step", "data_sha256", "tokens")), path
            assert 0 <= row["correct"] <= row["count"] == ref["count" if stage=="phase" else "digits"]
            assert all(math.isfinite(row[k]) for k in ("ce", "loss", "grad"))
        source.load_state_dict(state, strict=True)
        assert all(torch.isfinite(p).all() for p in source.parameters())
        facts[stage] = dict(params=meta["parameters"], logs=len(logs), tokens=logs[-1]["tokens"],
                            data_sha256=logs[-1]["data_sha256"], weights_sha256=adapt.digest(path/"final.pt"))
        if stage == "phase":
            source = sync(mode, state)
            assert not source.transition.any() and not source.signal.any()
            assert all(torch.equal(source.state_dict()[k], v) for k,v in state.items())
            shared = facts[stage]["weights_sha256"]
    return facts


def gold(name, case):
    """Parse each input segment, locating the answer tokens at noninitial markers."""
    x, y, indices = examples(name, case)
    targets, offsets = [], []
    start = 0
    for take, at, pause in case.turns:
        end = start + case.length + case.horizon + take + pause
        inputs = x[:, start:end]
        marks = inputs == 9
        assert torch.equal(marks, marks[:1].expand_as(marks))
        where = marks[0].nonzero().flatten()
        assert len(where) == take+1 and where[0] == case.length + case.horizon-1
        if at < take:
            assert int(where[1+at] - where[at]) == pause+1
        else:
            assert pause == 0
        assert not inputs[:, where[0]:][~marks[:, where[0]:]].any()
        data = inputs[:, :where[0]]
        assert ((data >= 0) & (data <= 8)).all() and (data.ne(0).sum(1) == case.length).all()
        if name == "copying":
            assert data[:, :case.length].ne(0).all()
        digits = data[data.ne(0)].view(case.batch, case.length)
        targets.append(digits[:, :take])
        offsets.append(where[1:] + start)
        start = end
    assert start == x.size(1) and torch.equal(torch.cat(offsets), indices)
    assert torch.equal(torch.cat(targets, 1), y)
    return targets


def prior(seed, path):
    folder = adapt.ROOT / "confirm" / f"visible-{seed}"
    meta = read(folder/"summary.json")
    assert meta["seed"] == seed and meta["mode"] == "visible"
    assert (meta["chunk"], meta["batch"]) == (CHUNK, BATCH)
    assert meta["path"] == str(path) and meta["weights_sha256"] == adapt.digest(path)
    assert meta["answers_sha256"] == adapt.digest(folder/"answers.pt")
    old = torch.load(folder/"answers.pt", map_location="cpu", weights_only=True)
    return meta["cases"], old


def evaluation(root, mode, seed, scratch, targets):
    tag = ("train-" if scratch else "cut-") + mode
    folder = root/"eval"/f"{tag}-{seed}"
    meta = read(folder/"summary.json")
    model, path = get_model(root, mode, seed, scratch)
    assert (meta["mode"], meta["seed"], meta["scratch"]) == (mode, seed, scratch)
    assert meta["path"] == str(path) and meta["weights_sha256"] == adapt.digest(path)
    assert meta["params"] == sum(p.numel() for p in model.parameters())
    assert (meta["chunk"], meta["batch"]) == (CHUNK, BATCH) == (2048, 16)
    assert meta["predictions_sha256"] == adapt.digest(folder/"answers.pt")
    pred = torch.load(folder/"answers.pt", map_location="cpu", weights_only=True)
    cases = cases_for(mode, scratch)
    assert meta["cases"] == json.loads(json.dumps({k:asdict(c) for k,c in cases.items()}))
    assert meta["rows"].keys() == pred.keys() == cases.keys()
    previous, answers = prior(seed, path) if tag == "cut-full" else ({}, {})
    rows, comparison = [], {}
    for name, case in cases.items():
        output = pred[name]
        assert output.dtype == torch.uint8 and output.max() < 10
        assert output.shape == (case.batch, sum(t[0] for t in case.turns))
        offset = correct = 0
        exact = torch.ones(case.batch, dtype=torch.bool)
        by_turn = []
        for symbols in targets[name]:
            stop = offset + symbols.size(1)
            hit = output[:, offset:stop].eq(symbols)
            correct += int(hit.sum())
            exact &= hit.all(1)
            by_turn.append(int(hit.all(1).sum()))
            offset = stop
        row = dict(n=case.batch, all_exact=int(exact.sum()), by_turn=by_turn,
                   correct=correct, digits=output.numel())
        assert row == meta["rows"][name], (tag, seed, name)
        if name in previous:
            assert meta["cases"][name] == previous[name] and answers[name].shape == output.shape
            comparison[name] = dict(changed=int((output != answers[name]).sum()), digits=output.numel())
        rows.append(dict(condition=tag, seed=seed, case=name, params=meta["params"],
                         streams=case.batch, all_exact=row["all_exact"], requests=case.batch*len(by_turn),
                         request_exact=sum(by_turn), digits=output.numel(), correct=correct,
                         first=by_turn[0], second=by_turn[1] if len(by_turn)>1 else "", last=by_turn[-1],
                         weights_sha256=meta["weights_sha256"], predictions_sha256=meta["predictions_sha256"]))
    assert comparison.keys() == previous.keys()
    return rows, comparison


@torch.inference_mode()
def audit(root):
    if not __debug__:
        raise RuntimeError("Enable assertions for the CPU audit")
    torch.set_num_threads(1)
    targets = {k:gold(k,c) for k,c in cases_for("full", False).items()}
    assert torch.equal(targets["single"][0], targets["copying"][0])
    results, training_runs, historical, rows = {}, {}, {}, []
    fields = ("streams", "all_exact", "requests", "request_exact", "digits", "correct")
    for seed in range(4):
        refs = references(seed)
        for scratch, modes in ((False, CUTS), (True, TRAINED)):
            for mode in modes:
                if scratch:
                    training_runs[f"{mode}-{seed}"] = training(root, mode, seed, refs)
                group, comparison = evaluation(root, mode, seed, scratch, targets)
                if comparison:
                    historical[seed] = comparison
                rows.extend(group)
                for row in group:
                    arm = results.setdefault(row["condition"], dict(params=row["params"], cases={}))
                    assert arm["params"] == row["params"]
                    cell = arm["cases"].setdefault(row["case"], dict.fromkeys(fields, 0))
                    cell.setdefault("by_seed", []).append(row["all_exact"])
                    for field in fields:
                        cell[field] += row[field]
    records = [item for cases in historical.values() for item in cases.values()]
    replay = dict(changed=sum(r["changed"] for r in records),
                  digits=sum(r["digits"] for r in records), by_seed=historical)
    return rows, dict(conditions=results, cells=len(rows), checkpoints=training_runs, replay=replay)


def export(root, dest):
    rows, report = audit(root)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (dest/"aggregate.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(len(rows), "audited rows,", report["replay"]["changed"], "differences out of",
          report["replay"]["digits"], "historic answer digits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dest", type=Path, required=True)
    export(**vars(parser.parse_args()))
