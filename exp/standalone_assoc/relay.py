"""Check training stability and dependency on each tap of the recall-only filter."""
import argparse
import json
from pathlib import Path

import torch

from exp.ablate_logkv import train as old, transfer
from .evaluate import ROOT, checkpoint, load
from . import oracle


@torch.inference_mode()
def check(root, seed):
    data, info = transfer.examples("dialogue")
    out = dict(seed=seed, data=info, models={})
    cohort = root if seed < 2 else root / "hold"
    for mode in ("point", "full", "relay"):
        path = checkpoint(cohort, "dialogue", mode, seed)
        model = load(path, mode).cuda().eval()
        row = dict(model_sha256=old.adapt.digest(path))
        out["models"][mode] = row
        if seed < 2:
            paired = json.loads((cohort / f"dialogue-{mode}-{seed}.json").read_text())
            assert paired["data"] == info and paired["model_sha256"] == row["model_sha256"]
            row["gold"] = paired["gold"]
        else:
            row["gold"] = oracle.evaluate(model, "dialogue", data, "cuda")
        if mode == "relay":
            row["cuts"] = {}
            saved = model.taps.clone()
            for lag in (1, 2, 3):
                model.taps.copy_(saved)
                model.taps[..., -lag].zero_()
                row["cuts"][str(lag)] = oracle.evaluate(model, "dialogue", data, "cuda")
            model.taps.zero_()
            row["cuts"]["all"] = oracle.evaluate(model, "dialogue", data, "cuda")
    (root/f"relay-{seed}.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(seed, {k:v["gold"]["32768-65536"]["get_accuracy"] for k,v in out["models"].items()},
          {k:v["32768-65536"]["get_accuracy"] for k,v in row["cuts"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--root", type=Path, default=ROOT)
    torch.set_num_threads(1)
    check(**vars(p.parse_args()))
