"""New data after freezing read interpolation. Compare each run to its own parent."""
import argparse
import json
from pathlib import Path

import torch

from exp.variable_memory.task import make_batch
from .copy_eval import CHUNK, N, sha
from .train import load, save
from .variable import TASKS, answers, counts


CASES = ((10, 32771), (15, 4127), (20, 4127), (28, 4127), (30, 4127), (32, 4127))
SEED = 931500


def examples(task, i):
    m, t = CASES[i]
    g = torch.Generator().manual_seed(SEED+i)
    x, y = make_batch(TASKS[task], m, t, 0, N, g)
    return x, y[:, -m:].clone()


def recount(raw):
    rows = []
    assert raw["seed"] == SEED and raw["chunk"] == CHUNK
    assert len(raw["cases"]) == len(CASES)
    for i, ((m, t), case) in enumerate(zip(CASES, raw["cases"], strict=True)):
        x, y = examples(raw["task"], i)
        assert torch.equal(case["inputs"], x) and torch.equal(case["targets"], y)
        row = dict(M=m, T=t, n=N)
        for name in ("contextual", "margin"):
            row[name] = counts(case[name], y)
        rows.append(row)
    return dict(task=raw["task"], rows=rows, seed=SEED, chunk=CHUNK)


def pair(run):
    info = json.loads((run/"config.json").read_text())
    assert info["variant"] == "margin" and info["task"] in TASKS
    files = {"contextual": run.parent/info["parent"]/"final.pt", "margin": run/"final.pt"}
    hashes = {name: sha(f) for name, f in files.items()}
    assert hashes["contextual"] == info["parent_sha256"]
    return info["task"], files, hashes


def audit(run):
    folder = run/"confirm"
    task, _, hashes = pair(run)
    meta = json.loads((folder/"summary.json").read_text())
    assert hashes == meta["checkpoint_sha256"] and meta["raw_sha256"] == sha(folder/"predictions.pt")
    result = recount(torch.load(folder/"predictions.pt", weights_only=True, map_location="cpu"))
    assert result == meta["result"] and result["task"] == task
    return result


@torch.inference_mode()
def evaluate(run):
    folder = run/"confirm"
    task, files, hashes = pair(run)
    models = {name: load(f)[0].cuda().eval() for name, f in files.items()}
    folder.mkdir()
    raw = dict(task=task, cases=[], seed=SEED, chunk=CHUNK)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (m, t) in enumerate(CASES):
            x, y = examples(task, i)
            case = dict(inputs=x, targets=y)
            for name, model in models.items():
                case[name] = answers(model, x, m, CHUNK)
            raw["cases"].append(case)
            print(run.name, m, t, *(counts(case[k], y)["exact"] for k in models), flush=True)
    result = recount(raw)
    torch.save(raw, folder/"predictions.pt")
    save(folder/"summary.json", dict(checkpoint_sha256=hashes,
         raw_sha256=sha(folder/"predictions.pt"), result=result))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    for path in opts.runs:
        evaluate(path)
