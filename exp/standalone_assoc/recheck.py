"""Repeat byte validation from checkpoints, including a boundary-excluded score."""
import argparse
import json
from pathlib import Path

import torch

from . import bytes_data, bytes_eval, train
from .evaluate import ROOT
from exp.ablate_logkv import train as old

MODES = ("point_no", "point", "self_no", "self", "full_no", "full", "relay", "content")


def recheck(root, seed, modes):
    _, valid, meta = bytes_data.load()
    torch.set_float32_matmul_precision("high")
    for mode in modes:
        run = root / f"bytes-{mode}-{seed}" / "phase"
        saved = json.loads((run/"eval.json").read_text())
        assert json.loads((run/"config.json").read_text())["data"] == meta
        path = run/"final.pt"
        scores = bytes_eval.evaluate(train.restore(path), valid, "cuda")
        scores["model_sha256"] = old.adapt.digest(path)
        assert scores["model_sha256"] == saved["model_sha256"]
        for kind in ("carry", "reset"):
            for name in saved[kind]:
                if name != "documents":
                    assert scores[kind][name] == saved[kind][name], (seed, mode, kind, name)
        (run/"checked.json").write_text(json.dumps(scores, allow_nan=False))
        print(mode, seed, scores["carry"]["0-2048"]["bpb"],
              scores["reset"]["interior"]["bpb"] - scores["carry"]["interior"]["bpb"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--modes", nargs="+", default=MODES)
    torch.set_num_threads(1)
    recheck(**vars(p.parse_args()))
