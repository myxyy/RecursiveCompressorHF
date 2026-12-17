"""Fixed-distance PCFG diagnostic with matched outer-symbol counterfactuals."""
import argparse
from pathlib import Path
from statistics import mean

import torch

from exp.ablate_logkv.transfer import sha
from exp.multihead_assoc.evaluate import store
from exp.streaming.tasks import BOS, OPEN, CLOSE, WORDS
from exp.sync_logkv.train import digest
from . import factory


def cases(depth, groups=512, seed=981705):
    """All depths use an 18-token input with the outer open at index one.

    For each interior the four examples differ only in the outer open. True
    inner closes are fed as in the standard gold-prefix evaluation.
    """
    if depth not in range(1, 9):
        raise ValueError(depth)
    gen = torch.Generator().manual_seed(seed)
    outer = torch.arange(4).repeat(groups).view(-1, 1)
    inner = torch.randint(4, (groups, 7), generator=gen)[:, :depth-1]
    opens = torch.cat((outer, inner.repeat_interleave(4, dim=0)), 1)
    words = torch.randint(len(WORDS), (groups, 16), generator=gen)[:, :18-2*depth]
    closes = opens.flip(1) + CLOSE[0]
    x = torch.cat((torch.full_like(outer, BOS), opens + OPEN[0],
                   WORDS[0] + words.repeat_interleave(4, dim=0), closes[:, :-1]), 1)
    assert x.size(1) == 18
    return x, closes


@torch.inference_mode()
def run(root, dest):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    out = dict(positions_between=16, groups=512, seed=981705, data={}, models={}, summary={})
    for d in range(1, 9):
        x, y = cases(d)
        out["data"][d] = dict(input_sha256=sha(x), close_sha256=sha(y))
    for mode in factory.MODES:
        rows = []
        for seed in (0, 1):
            model = factory.load(root, "pcfg", mode, seed).cuda()
            row = {}
            for d in range(1, 9):
                x, y = cases(d)
                pred = []
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for b in x.split(256):
                        logits, _ = model.step(b.cuda())
                        types = logits[:, -d:, CLOSE[0]:CLOSE[-1]+1]
                        assert torch.isfinite(types).all()
                        pred.append(types.argmax(-1).cpu() + CLOSE[0])
                predictions = torch.cat(pred)
                correct = predictions.eq(y)
                row[d] = dict(n=len(x), outer=int(correct[:, -1].sum()),
                              outer_accuracy=float(correct[:, -1].float().mean()),
                              all_four=int(correct[:, -1].view(-1, 4).all(1).sum()),
                              by_close=correct.sum(0).tolist(), all_closes=int(correct.all(1).sum()),
                              prediction_sha256=sha(predictions))
            out["models"][f"{mode}-{seed}"] = dict(
                weights_sha256=digest(factory.path(root, "pcfg", mode, seed, "phase")), results=row)
            rows.append(row)
        out["summary"][mode] = [mean(r[d]["outer_accuracy"] for r in rows) for d in range(1, 9)]
        print(mode, out["summary"][mode], flush=True)
    dest.mkdir(exist_ok=True, parents=True)
    store(dest / "nesting.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    run(**vars(p.parse_args()))
