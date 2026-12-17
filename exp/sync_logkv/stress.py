"""Probe early cancellation, pauses and many turns on held-out inputs."""
from dataclasses import dataclass, asdict
import argparse
import json
from pathlib import Path

import torch

from exp.variable_memory.task import make_batch
from .evaluate import predict
from .train import ROOT, digest, load


@dataclass(frozen=True)
class Stress:
    seed: int
    batch: int
    length: int
    horizon: int
    # Each entry is (number of answers requested, answers before pause, pause width).
    turns: list[tuple[int, int, int]]

    def examples(self):
        """Keep the first marker, truncate after K answers, optionally pause with blanks."""
        g = torch.Generator().manual_seed(self.seed)
        pieces, gold, indices = [], [], []
        start = 0
        for take, at, gap in self.turns:
            if not (0 < take <= self.length and 0 <= at <= take and gap >= 0):
                raise ValueError("Invalid truncation or pause")
            x, y = make_batch("selective-copying", self.length, self.horizon, 0, self.batch, g)
            pos = x.size(1) - self.length
            blank = x.new_zeros(self.batch, gap)
            pieces += [x[:, :pos+at], blank, x[:, pos+at:pos+take]]
            gold.append(y[:, pos:pos+take])
            idx = torch.arange(take)
            indices.append(start + pos + idx + (idx >= at).long()*gap)
            start += pos + take + gap
        return torch.cat(pieces, 1), torch.cat(gold, 1), torch.cat(indices)


PROBES = dict(
    normal=Stress(672401, 128, 10, 137, [(10, 0, 0)]*8),
    cancel=Stress(672401, 128, 10, 137, [(k, 0, 0) for k in [2, 10, 8, 10, 1, 10, 5, 10]]),
    pause=Stress(672401, 128, 10, 137, [(10, 4, 7)]*8),
    many=Stress(672402, 64, 10, 47, [(10, 0, 0)]*64),
)


def recount(case, output, gold):
    same = output.eq(gold)
    groups = same.split([t[0] for t in case.turns], dim=1)
    exact = torch.stack([turn.all(1) for turn in groups], 1)
    return dict(all_exact=int(exact.all(1).sum()), n=len(gold), by_turn=exact.sum(0).tolist(),
                correct=int(same.sum()), digits=same.numel())


def run(path, dest, cases, chunk=509, batch_size=32):
    model, meta = load(path)
    model.cuda()
    dest.mkdir(parents=True, exist_ok=False)
    answers, rows = {}, {}
    for name, case in cases.items():
        x, y, indices = case.examples()
        answers[name] = predict(model, x, chunk, batch_size).index_select(1, indices)
        rows[name] = recount(case, answers[name], y)
    torch.save(answers, dest/"answers.pt")
    report = dict(path=str(path), weights_sha256=digest(path), answers_sha256=digest(dest/"answers.pt"),
                  chunk=chunk, batch_size=batch_size, cases={k:asdict(v) for k,v in cases.items()},
                  rows=rows)
    (dest/"summary.json").write_text(json.dumps(report, indent=2))
    print(dest.name, {k:v["all_exact"] for k,v in rows.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    for name in args.runs:
        run(args.root/name/"final.pt", args.root/"stress"/name, PROBES)
