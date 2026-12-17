"""Unseen, matched streams to check the pointwise control chosen after the cuts."""
import argparse
from pathlib import Path
import json
import torch

from exp.sync_logkv.stress import Stress, recount
from exp.sync_logkv.train import digest
from .train import ROOT
from .evaluate import get_model, predict
from .report import gold

# Alternate same-length memorization and interrupted requests, across 160 turns.
# Different timing, digits and seed from the archived SyncLogKV splits.
CASES = {
    "many": Stress(1900771, 128, 10, 43, [(10,0,0)]*128),
    "mixed": Stress(1900772, 128, 10, 61, [
        (10, 3, 7), (6, 2, 191), (10, 0, 0), (4, 0, 0), (8, 4, 1),
        (10, 1, 29), (1, 0, 0), (10, 0, 0)]*4),
}
MODES = (("full",False), ("point",False), ("local", True), ("point",True), ("ffn",True))


def run(seed, root):
    for mode, scratch in MODES:
        key = ("train-" if scratch else "cut-") + mode
        dest = root/"confirm"/f"{key}-{seed}"
        dest.mkdir(parents=True, exist_ok=False)
        model, path = get_model(root, mode, seed, scratch)
        model.cuda()
        answers, rows = {}, {}
        for name, c in CASES.items():
            x, y, indices = c.examples()
            answers[name] = predict(model, x, 997, 16)[:, indices]
            rows[name] = recount(c, answers[name], y)
        torch.save(answers, dest/"answers.pt")
        meta = dict(seed=seed, mode=mode, scratch=scratch, chunk=997, batch=16,
                    checkpoint_sha256=digest(path), answers_sha256=digest(dest/"answers.pt"), rows=rows)
        (dest/"summary.json").write_text(json.dumps(meta, indent=2))
        print(seed,key,[r["all_exact"] for r in rows.values()],flush=True)


def check(root):
    if not __debug__:
        raise RuntimeError("Assertions required")
    report = {}
    targets = {k:gold(k, c) for k,c in CASES.items()}
    for mode, scratch in MODES:
        key = ("train-" if scratch else "cut-") + mode
        report[key] = {}
        for seed in range(4):
            dest = root/"confirm"/f"{key}-{seed}"
            info = json.loads((dest/"summary.json").read_text())
            _, path = get_model(root, mode, seed, scratch)
            assert (seed, mode, scratch) == (info["seed"], info["mode"], info["scratch"])
            assert digest(path) == info["checkpoint_sha256"]
            assert digest(dest/"answers.pt") == info["answers_sha256"]
            answers = torch.load(dest/"answers.pt", weights_only=True, map_location="cpu")
            assert answers.keys() == CASES.keys()
            for name, c in CASES.items():
                entries = report[key].setdefault(name, dict(by_seed=[], all_exact=0,
                    n=4*c.batch, request_exact=0, requests=4*c.batch*len(c.turns), digits=0, correct=0))
                golds = targets[name]
                match = answers[name].eq(torch.cat(golds, 1))
                hits = [int(t.all(1).sum()) for t in match.split([y.size(1) for y in golds], 1)]
                count = int(match.all(1).sum())
                assert info["rows"][name] == dict(all_exact=count,n=c.batch,by_turn=hits,
                                                   correct=int(match.sum()),digits=match.numel())
                entries["by_seed"].append(count)
                entries["all_exact"] += count
                entries["request_exact"] += sum(hits)
                entries["digits"] += match.numel()
                entries["correct"] += int(match.sum())
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, nargs="?")
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    if args.seed is None:
        print(json.dumps(check(args.root), indent=2))
    else:
        run(args.seed, args.root)
