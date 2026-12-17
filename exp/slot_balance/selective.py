"""Use the archived examples and previous six-point Selective Copying protocol."""
import argparse
from pathlib import Path

import torch

from exp.soft_logkv.selective import evaluate, sha
from .train import load, save


def run_eval(run):
    checkpoint = run / "final.pt"
    model, meta = load(checkpoint)
    assert meta["task"] == "selective"
    model.cuda().eval()
    folder = run / "selective"
    folder.mkdir(exist_ok=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = evaluate(model, folder)
    record = dict(checkpoint_sha256=sha(checkpoint), train=meta, result=result,
                  raw_sha256=sha(folder / "predictions.pt"))
    save(folder/"summary.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    run_eval(args.run)
