"""Inference-only test of whether learned head-specific timing matters."""
import argparse
from pathlib import Path

import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc import copy_eval
from exp.multihead_assoc.audit import TASKS
from exp.multihead_assoc.evaluate import store
from exp.soft_logkv import dialogue
from exp.standalone_assoc import bytes_data, bytes_eval, oracle
from exp.sync_logkv.evaluate import predict
from exp.sync_logkv.train import digest
from . import factory


@torch.no_grad()
def tie(model, donor):
    """Apply one trained clock everywhere. Keep address weights and signal maps."""
    if not 0 <= donor < model.heads:
        raise ValueError(donor)
    for p in (model.phase_actions.weight, model.phase_actions.bias, model.transition):
        if p is not None:
            heads = p.view(model.heads, -1)
            heads.copy_(heads[donor].clone().expand_as(heads))


@torch.inference_mode()
def run(root, task, mode, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    stage = "sync" if task == "selective" else "phase"
    dest = root / "eval" / f"{task}-{mode}-{seed}" / "tied"
    dest.mkdir(parents=True, exist_ok=True)
    if task == "bytes":
        _, inputs, info = bytes_data.load()
    elif task == "selective":
        case = copy_eval.CASES["many"]
        x, y, pos, chunk = copy_eval._examples("many", case)
        info = None
    else:
        inputs, info = transfer.examples(task)

    rows = []
    for donor in range(int(mode[1:])):
        model = factory.load(root, task, mode, seed, stage).cuda()
        tie(model, donor)
        row = dict(donor=donor)
        if task == "selective":
            a = predict(model, x, chunk, 16)[:, pos]
            path = dest / f"{donor}.pt"
            torch.save(a, path)
            row["answers_sha256"] = digest(path)
            row["many"] = copy_eval._score(case, x, y, pos, chunk, a)
        elif task == "bytes":
            row["bytes"] = bytes_eval.evaluate(model, inputs, "cuda")
        else:
            row["gold"] = oracle.evaluate(model, task, inputs, "cuda")
            if task == "dialogue":
                path = dest / f"{donor}.jsonl"
                tmp = path.with_suffix(".tmp")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    row["held"] = dialogue.run_group(model, "cuda", tmp, 60000, 16, None, 4096, 4)
                    row["replay"] = dialogue.feedback(model, "cuda", tmp, 16, 4096, 4)
                if row["replay"]["changed"]:
                    raise ValueError("Held-key transcript differs on replay")
                tmp.replace(path)
                row["held_sha256"] = digest(path)
        rows.append(row)
        print(task, mode, seed, donor, flush=True)
    out = dict(task=task, mode=mode, seed=seed, data=info, donors=rows,
               weights_sha256=digest(factory.path(root, task, mode, seed, stage)))
    store(dest / "result.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("task", choices=TASKS)
    p.add_argument("mode", choices=factory.MODES)
    p.add_argument("--root", type=Path, default=factory.ROOT)
    run(**vars(p.parse_args()))
