"""Audit the order-memory ablation, including paired controls and original data hashes."""

import argparse
import csv
import json
from pathlib import Path

import torch

from exp.streaming.tasks import BOS, END, OPEN
from .audit import audit, replay_train, sha
from .evaluate import load
from .pcfg_eval import BOUNDS
from .train import COPY, save

PREVIOUS = Path(__file__).resolve().parents[2] / "doc/experiments/trace-logkv-20261216"
RUNS = [f"{group}-{seed}" for group in ("assoc-joint", "assoc-joint4", "assoc-pcfg", "full-pcfg")
        for seed in range(3)] + [f"assoc-{task}-0" for task in (*COPY, "dialogue")]


def replay(run):
    """Can run independently on CPU while the GPU is still evaluating."""
    checkpoint = run / "final.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    replay_train(saved["meta"], saved["last"])
    save(run / "verified-inputs.json", dict(checkpoint_sha256=sha(checkpoint),
                                            data_sha256=saved["last"]["data_sha256"]))


def detail_copy(run, rows):
    """Count retained positions and adjacent repeats in the audited answers."""
    for task in dict.fromkeys(r["task"] for r in rows):
        source = run / task / (task + ".pt")
        saved = torch.load(source, map_location="cpu", weights_only=True)
        subset = [r for r in rows if r["task"] == task]
        for row, raw in zip(subset, saved["rows"], strict=True):
            target, pred = raw["targets"], raw["logits"].argmax(-1)
            counts = pred.eq(target).sum(0).tolist()
            assert row["T"] == raw["T"] and row["token_correct"] == sum(counts)
            row.update({f"digit_{i}_correct": n for i, n in enumerate(counts, 1)})
            row["predicted_repeats"] = int(pred[:, 1:].eq(pred[:, :-1]).sum())
            row["target_repeats"] = int(target[:, 1:].eq(target[:, :-1]).sum())


@torch.inference_mode()
def detail_pcfg(run, summary):
    """Keep streams that never emit END visible even when pooling completed sentences."""
    model, _ = load(run / "final.pt")
    logits, _ = model.predict(torch.tensor([BOS]))
    p = logits[0].softmax(-1)
    history = torch.load(run / "pcfg/free.pt", map_location="cpu", weights_only=True)["history"]
    assert history.shape == (4, 65537) and history[:, 0].eq(BOS).all()
    tokens = history[:, 1:]
    streams = []
    active = {}
    assert int(tokens.eq(END).sum()) == summary["overall"]["sentence_count"]
    for a, b in zip(BOUNDS, BOUNDS[1:]):
        counts = tokens[:, a:b].eq(END).sum(1)
        assert int(counts.sum()) == summary["windows"][f"{a}-{b}"]["sentence_count"]
        active[f"{a}-{b}"] = int(counts.gt(0).sum())
    for seq in tokens:
        ends = seq.eq(END).nonzero().flatten()
        streams.append(dict(first_end=int(ends[0])+1 if len(ends) else None,
                            completed=len(ends), zeros=int(seq.eq(0).sum()),
                            late_completed=int((ends >= 32768).sum()),
                            late_zeros=int(seq[32768:].eq(0).sum())))
    return dict(cpu_fp32_zero_after_bos=float(p[0]), cpu_fp32_open_after_bos=float(p[list(OPEN)].sum()),
                streams_with_end=active, streams=streams)


def collect(root, destination):
    previous = json.loads((PREVIOUS / "audit.json").read_text())["runs"]
    gold = json.loads((root / "pcfg-gold.json").read_text())
    results, copies = {}, []
    for name in RUNS:
        run = root / name
        record, rows = audit(run, False)
        check = json.loads((run / "verified-inputs.json").read_text())
        assert all(check[k] == record[k] for k in ("checkpoint_sha256", "data_sha256"))
        kind, rest = name.split("-", 1)
        assert rest == f'{record["task"]}-{record["seed"]}'
        assert record["window"] == (0 if kind == "assoc" else 16)
        assert record["steps"] == {"joint": 2400, "joint4": 3200}.get(record["task"], 1600)
        if rest in previous:
            for key in ("tokens", "steps", "data_sha256"):
                assert record[key] == previous[rest][key], (name, key)
        expected = 2 if record["task"].startswith("joint") else int(record["task"] in COPY)
        assert sum(r["task"] in COPY for r in rows) == expected * 41
        detail_copy(run, rows)
        if name == "assoc-joint-0":
            assert sum(r["T"] == 2**24 for r in rows) == 2
        if "dialogue" in record:
            assert not record["diagnostics"]["feedback"]["changed"]
            info = json.loads((run / "dialogue/summary.json").read_text())
            record["dialogue"]["max_passes"] = info.get("dialogue_passes", 12)
            record["dialogue"]["stress"]["sequential_fallbacks"] = (
                info["result"]["stress"]["sequential_fallbacks"])
        if "pcfg" in record:
            record["pcfg"]["completion"] = detail_pcfg(run, record["pcfg"]["free"])
            paired = gold["runs"][name]
            assert paired["checkpoint_sha256"] == record["checkpoint_sha256"]
            for a, b in zip(BOUNDS, BOUNDS[1:]):
                window = paired["windows"][f"{a}-{b}"]
                assert window["tokens"] == 4 * (b-a) and window["nll"] >= 0
                assert 0 <= window["illegal_probability"] <= 1
        results[name] = record
        copies.extend(rows)
        print(name, "passed", flush=True)
    for seed in range(3):
        left, right = results[f"assoc-pcfg-{seed}"], results[f"full-pcfg-{seed}"]
        assert left["data_sha256"] == right["data_sha256"]
        for group in ("assoc-joint", "assoc-joint4", "full-pcfg"):
            assert left["shared_init_sha256"] == results[f"{group}-{seed}"]["shared_init_sha256"]
    destination.mkdir(exist_ok=True, parents=True)
    with (destination / "copy.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=copies[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(copies)
    save(destination / "audit.json", dict(training_replayed=True, matched_inputs=True,
                                           paired_pcfg_initialization=True, runs=results))
    save(destination / "pcfg-gold.json", gold)


def main():
    if not __debug__:
        raise RuntimeError("Audit requires assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--replay", nargs="+", choices=RUNS + ["all"])
    phase.add_argument("--collect", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.replay:
        for name in (RUNS if args.replay == ["all"] else args.replay):
            replay(args.root / name)
            print(name, "training data verified", flush=True)
    else:
        collect(args.root, args.collect)


if __name__ == "__main__":
    main()
