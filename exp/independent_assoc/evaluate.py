"""Evaluate learned policies and the previously fixed copy adjustment separately."""
import argparse
from pathlib import Path

import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc import copy_eval, intervene
from exp.multihead_assoc.audit import TASKS
from exp.multihead_assoc.evaluate import generate, store
from exp.standalone_assoc import bytes_data, bytes_eval, oracle
from exp.sync_logkv.evaluate import predict
from exp.sync_logkv.train import digest
from . import factory


def copies(model, run):
    # Include the previous follow-up set without changing any of its settings.
    answers, extra = {}, {}
    scores = copy_eval.evaluate(model, "cuda", answers=answers)
    torch.save(answers, run / "answers.pt")
    for name, case in intervene.FRESH.items():
        x, y, pos = case.examples()
        extra[name] = predict(model, x, 997, 16)[:, pos].cpu()
    torch.save(extra, run / "extra.pt")
    return dict(copy=scores, answers_sha256=digest(run / "answers.pt"),
                extra={k: copy_eval._score(c, *c.examples(), 997, extra[k])
                       for k, c in intervene.FRESH.items()},
                extra_sha256=digest(run / "extra.pt"), transition=model.transition.tolist())


@torch.inference_mode()
def evaluate(root, task, mode, seed, adjusted=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    stage = "sync" if task == "selective" else "phase"
    model = factory.load(root, task, mode, seed, stage).cuda()
    run = root / "eval" / f"{task}-{mode}-{seed}"
    intervention = "both" if adjusted else "unchanged"
    if adjusted:
        intervene.change(model, intervention)
        run = run / "adjusted"
    run.mkdir(parents=True, exist_ok=True)
    row = dict(task=task, mode=mode, seed=seed, stage=stage, intervention=intervention,
               weights_sha256=digest(factory.path(root, task, mode, seed, stage)),
               parameters=sum(p.numel() for p in model.parameters()))
    if task == "selective":
        row.update(copies(model, run))
        print("128", row["copy"]["many"]["all_exact"], row["extra"]["repeat"]["all_exact"])
    elif task == "bytes":
        _, valid, row["data"] = bytes_data.load()
        row["bytes"] = bytes_eval.evaluate(model, valid, "cuda")
        print("BPB", row["bytes"]["carry"]["0-2048"]["bpb"])
    else:
        inputs, row["data"] = transfer.examples(task)
        row["gold"] = oracle.evaluate(model, task, inputs, "cuda")
        if task == "dialogue":
            generate(model, row, inputs, run)
            print("GET", row["feedback"]["late"]["exact_accuracy"], row["held"]["accuracy"])
        else:
            print("PCFG", row["gold"]["32768-65536"]["close_accuracy"])
    store(run / "result.json", row)
    print(task, mode, seed, intervention, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("task", choices=TASKS)
    p.add_argument("mode", choices=factory.MODES)
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--adjusted", action="store_true")
    evaluate(**vars(p.parse_args()))
