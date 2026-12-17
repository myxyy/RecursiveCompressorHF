"""Post-training interventions at T=8192 and SET slot usage during initialization."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch

from exp.streaming.tasks import BOS, EOT, KEYS, SET
from . import selective as sc
from .train import save, load


def initial_writes(model, path):
    # Replay the first block of each held-key stream with the original batch size.
    histories = [[BOS] for _ in range(16)]
    positions = [[] for _ in histories]
    with path.open() as f:
        for row in map(json.loads, f):
            i = row["replica"]
            seq = histories[i]
            if len(seq) >= sc.CHUNK:
                continue
            assert len(seq) == row["start"]
            if row["turn"] < len(KEYS):
                assert row["prompt"][1:3] == [SET, KEYS[len(positions[i])]]
                positions[i].append(len(seq) + 3)
            seq.extend(row["prompt"] + row["fed"])
            if row["externally_inserted_eot"]:
                seq.append(EOT)
            if len(histories[-1]) >= sc.CHUNK:
                break
    ids = torch.tensor([s[:sc.CHUNK] for s in histories], device="cuda")
    assert ids.shape == (16, 4096)
    writes = []
    for base in range(0, 16, 4):
        trace = []
        model.step(ids[base:base+4], diag=trace)
        writes.append(trace[0][0].cpu())
    u = torch.cat(writes)[torch.arange(16)[:, None], torch.tensor(positions)]
    assert u.shape == (16, len(KEYS), model.config.slots)
    maxima, slots = u.max(-1)
    distinct = [len(set(s)) for s in slots.tolist()]
    return dict(keys=list(KEYS), distinct=distinct, median_distinct=median(distinct),
                top=slots.tolist(), median_strength=median(maxima.flatten().tolist()),
                ties=int(((u == maxima[..., None]).sum(-1) > 1).sum()))


def selective_ablation(run, item):
    y, positions = sc.archived()[sc.PROBE]
    x = sc.inputs(sc.PROBE, y, positions)
    raw = torch.load(run / "selective/predictions.pt", map_location="cpu", weights_only=True)
    original = next(r for r in raw["rows"] if r["T"] == sc.PROBE)["logits"]
    tests = {}
    for mode in ("intact", "off", "static"):
        model, _ = load(run / "final.pt")
        if mode == "off":
            model.out.weight.zero_()
        if mode == "static":
            if model.key is None:
                continue
            model.key.weight.zero_()
        model.cuda()
        predictions = []
        for batch in x.split(sc.BATCH):
            state, answers = None, []
            for block in batch.split(sc.CHUNK, 1):
                logits, state = model.step(block.cuda(), state)
                answers.append(logits[:, -sc.M:].float().cpu())
            predictions.append(torch.cat(answers, 1)[:, -sc.M:])
        z = torch.cat(predictions)
        assert torch.isfinite(z).all()
        if mode == "intact":
            assert torch.equal(original, z)
        pred = z.argmax(-1)
        match = pred == y
        tests[mode] = dict(digits=int(match.sum()), total=y.numel(), n=len(y),
                           exact=int(match.all(-1).sum()), changed=int((pred != original.argmax(-1)).sum()))
    row = next(r for r in item["result"]["rows"] if r["T"] == sc.PROBE)
    assert all(tests["intact"][k] == row[k] for k in ("digits", "exact", "n"))
    return tests


@torch.inference_mode()
def probe(root, report):
    records = json.loads((report / "audit.json").read_text())["runs"]
    results = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for name, item in records.items():
            run = root / name
            assert sc.sha(run / "final.pt") == item["checkpoint_sha256"]
            if item["meta"]["task"] == "dialogue":
                path = run / "dialogue/stress.jsonl"
                assert sc.sha(path) == item["result"]["raw_sha256"]["stress"]
                model, _ = load(run / "final.pt")
                result = initial_writes(model.cuda(), path)
                print(name, result["median_distinct"], result["median_strength"], result["ties"])
            else:
                result = selective_ablation(run, item)
                print(name, {k: v["digits"] for k, v in result.items()})
            results[name] = result
    save(report / "probe.json", dict(T=sc.PROBE, runs=results))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    probe(args.root, args.report)
