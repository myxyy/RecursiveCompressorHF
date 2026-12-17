"""Gold-prefix scores with exactly the prompts, seeds and windows used by feedback."""
import argparse
import json
from pathlib import Path

import torch

from exp.ablate_logkv import train as old
from . import feedback
from .evaluate import ROOT, checkpoint, load

MODES = ("bare", "point", "relay", "self_no", "self", "local", "full", "content")


@torch.inference_mode()
def teacher(model, device, *, streams=16, length=65536, chunk=4096, seed=50000):
    draft, _, turns = feedback._draft(seed, streams, length)
    ids = draft.clone()
    row, _, pos, target = turns.T
    ids[row, pos] = target  # EOT already present. Nothing after a partial final turn is scored.
    pred = torch.full_like(ids, -1)
    state = None
    device = torch.device(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for start in range(0, length, chunk):
            x = ids[:, start:start+chunk].to(device)
            logits, state = model.step(x, state)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite greedy predictions")
            destination = pred[:, start+1:start+chunk+1]
            destination.copy_(logits[:, :destination.size(1)].argmax(-1).cpu())
    return dict(early=feedback._score(pred, turns, 0, 2048),
                late=feedback._score(pred, turns, length//2, length),
                all=feedback._score(pred, turns, 0, length))


def paired(root, seed, modes):
    for mode in modes:
        path = checkpoint(root, "dialogue", mode, seed)
        model = load(path, mode).cuda().eval()
        scores = teacher(model, "cuda")
        scores["model_sha256"] = old.adapt.digest(path)
        (root/f"paired-{mode}-{seed}.json").write_text(json.dumps(scores, indent=2) + "\n")
        print(mode, seed, scores["late"]["value_accuracy"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--modes", nargs="+", default=MODES)
    torch.set_num_threads(1)
    paired(**vars(p.parse_args()))
