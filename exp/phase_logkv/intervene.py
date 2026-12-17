"""Derive an inference-only run with unchanged tensors and training records."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil

import torch

from models.phase_logkv import PhaseConfig, configuration
from .copy_eval import sha
from .train import save


def verify(run, obj):
    meta = obj["meta"]
    assert meta["variant"] in ("active", "read", "margin")
    source = run.parent / meta["parent"]
    assert source.name == f'{meta["task"]}-contextual-{meta["seed"]}'
    assert sha(source/"final.pt") == meta["parent_sha256"]
    old = torch.load(source/"final.pt", map_location="cpu", weights_only=True)
    assert old["meta"]["variant"] == "contextual"
    previous = PhaseConfig(**old["meta"]["config"])
    assert previous == configuration("contextual", previous.vocab_size)
    assert PhaseConfig(**meta["config"]) == configuration(meta["variant"], previous.vocab_size)
    assert meta == dict(old["meta"], variant=meta["variant"], config=meta["config"],
                        parent=source.name, parent_sha256=meta["parent_sha256"])
    assert old["last"] == obj["last"] and old["model"].keys() == obj["model"].keys()
    for key, tensor in old["model"].items():
        assert torch.equal(tensor, obj["model"][key]), key
    assert sha(source/"train.jsonl") == sha(run/"train.jsonl")


def derive(source, variant):
    checkpoint = source/"final.pt"
    obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
    before = obj["meta"]
    assert before["variant"] == "contextual" and before == json.loads((source/"config.json").read_text())
    run = source.parent / f'{before["task"]}-{variant}-{before["seed"]}'
    run.mkdir(exist_ok=False)
    updated = configuration(variant, before["config"]["vocab_size"])
    obj["meta"] = dict(before, variant=variant, config=asdict(updated),
                       parent=source.name, parent_sha256=sha(checkpoint))
    shutil.copyfile(source/"train.jsonl", run/"train.jsonl")
    verify(run, obj)
    save(run/"config.json", obj["meta"])
    torch.save(obj, run/"final.pt")
    print("derived", run.name, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--variant", choices=("active", "read", "margin"), default="active")
    torch.set_num_threads(1)
    args = parser.parse_args()
    for path in args.sources:
        derive(path, args.variant)
