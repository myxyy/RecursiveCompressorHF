"""Separate fresh-environment test of the exploratory mild/2 checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from exp.soft_logkv.dialogue import feedback, run_group
from exp.streaming.audit import audit_dialogue
from exp.streaming.tasks import EOT, GET, OK, SET
from exp.trace_logkv.audit import sha
from exp.trace_logkv.dialogue_eval import _prompts
from .train import load, save

FREE_SEED = 80000
STRESS_SEED = 90000
N_FREE = 8
N_HELD = 64


def recount(folder, result):
    free = result["free"]
    audit = audit_dialogue(folder/"free.jsonl", free)
    late = [row for row in audit["windows"] if 32768 < row["end_position"] <= 65536]
    for key in ("correct", "questions"):
        assert free["windows"]["32768-65536"][key] == sum(x[key] for x in late)
    ok = n = 0
    with (folder/"stress.jsonl").open() as src:
        for i in range(N_HELD):
            state, pos = {}, 1
            prompts = list(_prompts(STRESS_SEED+i, True))
            held = {p[2] for p in prompts[-8:]}
            assert len(held) == 8 and held.isdisjoint(p[2] for p in prompts[16:-8])
            for turn, p in enumerate(prompts):
                r = json.loads(next(src))
                assert (r["replica"], r["turn"], r["start"], r["prompt"]) == (i, turn, pos, p)
                key = p[2]
                if p[1] == SET:
                    state[key] = p[3]
                answer = [state[key] if p[1] == GET else OK, EOT]
                assert r["target"] == answer and r["fed"] == r["prediction"]
                if turn >= len(prompts)-8:
                    assert p[1] == GET
                    n += 1
                    ok += r["prediction"] == answer
                pos += len(p)+len(r["fed"])+int(r["externally_inserted_eot"])
                assert r["end"] == pos
        assert not src.read()
    assert n == N_HELD*8 == result["stress"]["questions"]
    assert ok == result["stress"]["correct"]


@torch.inference_mode()
def confirm(run, folder):
    checkpoint = run/"final.pt"
    model, meta = load(checkpoint)
    assert (meta["variant"], meta["seed"]) == ("mild", 2)
    model.cuda().eval()
    folder.mkdir(parents=True, exist_ok=False)
    result = dict(checkpoint_sha256=sha(checkpoint), feedback={}, raw_sha256={})
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for label, seed, n, length in (("free", FREE_SEED, N_FREE, 65536),
                                       ("stress", STRESS_SEED, N_HELD, None)):
            path = folder/(label+".jsonl")
            result[label] = run_group(model, "cuda", path, seed, n, length, 4096, 4)
            check = feedback(model, "cuda", path, n, 4096, 4)
            assert not check["changed"]
            result["feedback"][label] = check
            result["raw_sha256"][label] = sha(path)
    recount(folder, result)
    save(folder/"summary.json", result)
    print(result["free"]["windows"]["32768-65536"], result["stress"]["correct"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification")
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    confirm(args.run, args.folder)
