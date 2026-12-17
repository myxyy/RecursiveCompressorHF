"""Remove extra erasure (or strength/temperature boosts) at frozen weights."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from exp.ablate_logkv import transfer
from exp.multihead_assoc import copy_eval
from exp.multihead_assoc.audit import LATE, TASKS, read
from exp.multihead_assoc.evaluate import store
from exp.standalone_assoc import bytes_data, bytes_eval, oracle
from exp.sync_logkv.train import digest

from . import factory


@contextmanager
def disable(model):
    """Only change retention for erase and sparse. Their write distribution remains."""
    with ExitStack() as stack:
        for block in model.blocks:
            m = block.memory
            if m.mode in ("erase", "sparse"):

                def remove(*args, original=m.coefficients):
                    _, write, aux = original(*args)
                    return 1 - write, write, aux

                stack.enter_context(patch.object(m, "coefficients", remove))
            else:
                stack.enter_context(patch.object(m, "mode", "base"))
        yield


@torch.inference_mode()
def usage(model, ids):
    """Average mass per token and head over a short complete prefix (one layer at a time)."""
    rows = []

    def track(k, u, v, state):
        loss = (1 - u - k).clamp_min(0.0)
        # Roundoff of individual complements need not indicate actual erasure.
        rows.append(
            {
                "write": u.sum(-1).mean((0, 1)).tolist(),
                "erase": loss.sum(-1).mean((0, 1)).tolist(),
                "erase_only": ((loss > 1.0e-6) & (u == 0)).float().sum(-1).mean((0, 1)).tolist(),
            }
        )

    with ExitStack() as stack:
        for b in model.blocks:
            stack.enter_context(patch.object(b.memory, "monitor", track))
        model.step(ids.to(model.emb.weight.device))
    return {"examples": len(ids), "width": ids.size(1), "sha256": transfer.sha(ids), "layers": rows}


@torch.inference_mode()
def ablate(root, mode, seed, task, stage, inputs):
    torch.set_float32_matmul_precision("high" if task == "bytes" else "highest")
    folder = root / "eval" / f"{task}-{mode}-{seed}" / stage
    base = read(folder / "result.json")
    h = digest(factory.path(root, task, mode, seed, stage))
    assert h == base["weights_sha256"]
    model = factory.load(root, task, mode, seed, stage).cuda()
    output = {"task": task, "mode": mode, "seed": seed, "stage": stage, "weights_sha256": h}
    if task == "bytes":
        ids = inputs[inputs[:, 2048] >= 0][:16, :2048]
    elif task == "selective":
        ids = inputs[0][:16, :997]
    else:
        ids = inputs[0][:16, :2048]
    output["usage"] = usage(model, ids.contiguous())
    with disable(model):
        if task == "selective":
            x, _y, pos, chunk = inputs
            predictions = []
            for batch in x.split(16):
                state, parts = None, []
                for part in batch.split(chunk, 1):
                    scores, state = model.step(part.cuda(), state)
                    if not torch.isfinite(scores).all():
                        raise FloatingPointError("Nonfinite copy score")
                    parts.append(scores.argmax(-1).byte().cpu())
                predictions.append(torch.cat(parts, 1)[:, pos])
            answers = torch.cat(predictions)
            torch.save(answers, folder / "ablated.pt")
            output.update(
                copy=copy_eval._score(copy_eval.CASES["many"], *inputs, answers),
                sha256=digest(folder / "ablated.pt"),
            )
            old, new = base["copy"]["many"]["request_accuracy"], output["copy"]["request_accuracy"]
        elif task == "bytes":
            output["bytes"] = bytes_eval.evaluate(model, inputs, "cuda")
            old, new = [b["bytes"]["carry"]["0-2048"]["bpb"] for b in (base, output)]
        else:
            output["gold"] = oracle.evaluate(model, task, inputs, "cuda")
            key = "get_accuracy" if task == "dialogue" else "close_accuracy"
            old, new = [b["gold"][LATE][key] for b in (base, output)]
    output.update(original=old, ablated=new)
    store(folder / "ablated.json", output)
    print(task, mode, seed, stage, old, new, flush=True)


def run(root, modes, tasks):
    torch.set_num_threads(1)
    for task in tasks:
        if task == "selective":
            inputs = copy_eval._examples("many", copy_eval.CASES["many"])
        elif task == "bytes":
            _, inputs, _ = bytes_data.load()
        else:
            inputs, _ = transfer.examples(task)
        for mode in modes:
            for stage in ("sync", "reuse") if task == "selective" else ("phase",):
                for seed in range(TASKS[task]):
                    ablate(root, mode, seed, task, stage, inputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--modes", choices=factory.PAIRED[1:], nargs="+", default=factory.PAIRED[1:])
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    run(**vars(p.parse_args()))
