"""Separate evaluation of PCFG extrapolation given a grammatical prefix."""

import argparse
import hashlib
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from exp.streaming.audit import Parser
from exp.streaming.tasks import BOS, batch
from .audit import sha
from .evaluate import load
from .pcfg_eval import BOUNDS, REPLICAS, SEED
from .train import save


def examples(length, replicas=REPLICAS):
    # One independent oracle per stream, as in exp.streaming.evaluate.pcfg (gold mode).
    data = [batch("pcfg", length, 1, random.Random(SEED + i)) for i in range(replicas)]
    x, y = (torch.cat(rows) for rows in zip(*data))
    assert x[:, 0].eq(BOS).all() and torch.equal(x[:, 1:], y[:, :-1])
    legal = torch.zeros(replicas, length, 64, dtype=torch.bool)
    for i, stream in enumerate(y.tolist()):
        parser = Parser()
        for j, token in enumerate(stream):
            legal[i, j, list(parser.allowed())] = True
            assert parser.feed(token)
    return x, y, legal


@torch.inference_mode()
def measure(model, data, bounds=BOUNDS, chunk=4096):
    x, y, legal = data
    assert x.shape == y.shape and x.shape[1] == bounds[-1]
    state, scores = None, []
    for block in x.split(chunk, dim=1):
        logits, state = model.step(block, state)
        scores.append(logits.float())
    scores = torch.cat(scores, dim=1)
    nll = F.cross_entropy(scores.transpose(1, 2), y, reduction="none")
    illegal = (scores.softmax(-1) * ~legal).sum(-1)
    return {f"{a}-{b}": dict(tokens=len(x)*(b-a), nll=float(nll[:, a:b].double().mean()),
                            illegal_probability=float(illegal[:, a:b].double().mean()))
            for a, b in zip(bounds, bounds[1:])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    cpu = examples(BOUNDS[-1])
    digest = hashlib.sha256(cpu[1].numpy().tobytes()).hexdigest()
    data = [t.cuda() for t in cpu]
    results = {}
    for group in ("assoc-pcfg", "full-pcfg", "assoc-joint4"):
        for seed in range(3):
            name = f"{group}-{seed}"
            checkpoint = args.root / name / "final.pt"
            model, meta = load(checkpoint)
            assert meta["seed"] == seed and meta["task"] in ("pcfg", "joint4")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                windows = measure(model.cuda(), data)
            results[name] = dict(checkpoint_sha256=sha(checkpoint), windows=windows)
            print(name, windows["0-2048"], windows["32768-65536"], flush=True)
    save(args.out, dict(oracle_seeds=list(range(SEED, SEED + REPLICAS)), targets_sha256=digest,
                        chunk=4096, runs=results))


if __name__ == "__main__":
    main()
