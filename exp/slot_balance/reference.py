"""Import the four archived tied4 controls and prepare paired inference interventions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil

import torch

from exp.soft_logkv.selective import sha
from .train import make, save


def prepare(run, source, original, variant, threshold):
    run.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "train.jsonl", run / "train.jsonl")
    checkpoint = source / "final.pt"
    digest = sha(checkpoint)
    if original is not None:
        assert original["checkpoint_sha256"] == digest
    if threshold is None:
        shutil.copyfile(checkpoint, run / "final.pt")
        shutil.copyfile(source / "config.json", run / "config.json")
        shutil.copytree(source / "dialogue", run / "dialogue")
        return
    obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = obj["meta"]
    assert meta["task"] == "dialogue" and not meta["config"].get("threshold", 0.)
    cfg = asdict(make("base", meta["seed"])[0].config)
    cfg.update(meta["config"])
    cfg["threshold"] = threshold
    meta.update(parent=meta["variant"], parent_sha256=digest, variant=variant, config=cfg)
    save(run/"config.json", meta)
    torch.save(obj, run/"final.tmp")
    (run/"final.tmp").rename(run/"final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prior = json.loads((args.archive/"report/audit.json").read_text())["runs"]
    for seed in range(4):
        name = f"dialogue-tied4-{seed}"
        for variant, threshold in [("base", None), ("post", .1)]:
            prepare(args.root/f"dialogue-{variant}-{seed}", args.archive/name,
                    prior[name], variant, threshold)
