"""Measure free GET accuracy by collision status of the actual queried key."""
import argparse
import json
from pathlib import Path

import torch

from exp.streaming.tasks import BOS, EOT, KEYS, SET
from exp.trace_logkv.audit import sha
from .train import load, save


def strata(slots, key, correct, late):
    """Partition GETs by whether any other latest SET wrote most to the same slot."""
    own = slots.gather(1, key[:, None])
    collision = (own == slots).sum(1) > 1
    result = {}
    for name, selected in (("overall", torch.ones_like(late)), ("late", late)):
        result[name] = {}
        for label, same in (("shared", collision), ("unique", ~collision)):
            mask = selected & same
            result[name][label] = dict(n=int(mask.sum()), correct=int((mask & correct).sum()))
    return result


@torch.inference_mode()
def evaluate(run):
    folder = run / "dialogue"
    info = json.loads((run/"diagnostics.json").read_text())
    assert info["checkpoint_sha256"] == sha(run/"final.pt")
    assert info["raw_sha256"]["free"] == sha(folder/"free.jsonl")
    histories = [[BOS] for _ in range(4)]
    last = [[-1]*len(KEYS) for _ in histories]
    get = []
    with (folder/"free.jsonl").open() as f:
        for row in map(json.loads, f):
            i, k = row["replica"], KEYS.index(row["key"])
            x = histories[i]
            assert len(x) == row["start"]
            if row["prompt"][1] == SET:
                last[i][k] = len(x)+3
            else:
                assert min(last[i]) >= 0
                get.append((i, last[i].copy(), k, row["correct"], len(x) >= 32768))
            x.extend(row["prompt"] + row["fed"])
            if row["externally_inserted_eot"]:
                x.append(EOT)
    width = (max(map(len, histories))+4095)//4096*4096
    ids = torch.tensor([x+[BOS]*(width-len(x)) for x in histories], device="cuda")
    model, _ = load(run/"final.pt")
    model.cuda().eval()
    state, top = None, []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for part in ids.split(4096, 1):
            trace = []
            _, state = model.step(part, state, diag=trace)
            top.append(trace[0][0].cpu().argmax(-1))
    # For tied maxima use the first index, as in the standard diagnostic.
    i, positions, key, correct, late = map(torch.tensor, zip(*get))
    slots = torch.cat(top, 1)[i[:, None], positions]
    result = strata(slots, key, correct, late)
    assert info["midstream"]["queried_collision_rate"] == result["overall"]["shared"]["n"]/len(get)
    summary = json.loads((folder/"summary.json").read_text())["result"]["free"]
    for name, row in (("overall", summary["overall"]), ("late", summary["windows"]["32768-65536"])):
        assert row["questions"] == sum(v["n"] for v in result[name].values())
        assert row["correct"] == sum(v["correct"] for v in result[name].values())
    save(run/"conditional.json", result)
    print(run.name, result["late"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    for path in args.runs:
        evaluate(path)
