"""Optional CPU prefetch to overlap synthetic generation with the copying runs."""
import argparse
from pathlib import Path
import torch
from .train import ROOT, pre


def cache(root, task, seed):
    path = root / "data" / f"{task}-{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    stream = pre.training_batches(task, seed, "standard")
    # Token IDs and ignored labels (-100) all fit in signed int8.
    batches = [(x.to(torch.int8), y.to(torch.int8)) for x, y in (next(stream) for _ in range(pre.STEPS))]
    torch.save(batches, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    print(path, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("dialogue", "pcfg"))
    p.add_argument("seed", type=int)
    p.add_argument("--root", type=Path, default=ROOT)
    cache(**vars(p.parse_args()))
