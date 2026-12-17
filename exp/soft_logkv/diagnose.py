"""Additional retrieval diagnostics on the generated and gold dialogue streams."""
import argparse
import json
from pathlib import Path
import random

import torch

from exp.streaming import tasks
from exp.trace_logkv.audit import sha
from .dialogue import feedback
from .train import load, save


def held_retention(model, path):
    """Check survival of the most-written slot at each held SET value up to its GET key.

    This is one direct path from the SET value. Other positions, including
    subsequent contextual representations, may also carry information.
    """
    histories = [[tasks.BOS] for _ in range(16)]
    last = [{} for _ in histories]
    probes = [[] for _ in histories]
    for line in path.open():
        row = json.loads(line)
        i, key = row["replica"], row["key"]
        seq = histories[i]
        assert len(seq) == row["start"]
        if row["operation"] == "set":
            last[i][key] = len(seq)+3
        elif row["turn"] >= len(tasks.KEYS)+5500:
            probes[i].append((last[i][key], len(seq)+2))
        seq.extend(row["prompt"] + row["fed"])
        if row["externally_inserted_eot"]:
            seq.append(tasks.EOT)
    assert all(len(p) == 8 for p in probes)
    observations = []
    for base in range(0, 16, 4):
        seqs = histories[base:base+4]
        width = 4096 * ((max(map(len, seqs))+4095)//4096)
        ids = torch.tensor([s+[tasks.BOS]*(width-len(s)) for s in seqs], device="cuda")
        diag, state = [], None
        for part in ids.split(4096, 1):
            _, state = model.step(part, state, diag=diag)
        writes, reads = (torch.cat(xs, 1).cpu() for xs in zip(*diag))
        for i in range(4):
            for a, b in probes[base+i]:
                w, r = writes[i, a], reads[i, b]
                slot = int(w.argmax())
                other = writes[i, a+1:b, slot].double()
                observations.append(dict(strength=float(w[slot]), later_writes=int(other.count_nonzero()),
                                         survival=float((1-other).prod()), read=float(r[slot]),
                                         same=bool(slot == int(r.argmax()))))
    return observations


@torch.inference_mode()
def diagnose(run):
    model, meta = load(run / "final.pt")
    model.cuda().eval()
    assert meta["task"] == "dialogue"
    folder = run / "dialogue"
    result = dict(checkpoint_sha256=sha(run / "final.pt"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result["replay_997"] = feedback(model, "cuda", folder/"free.jsonl", 4, 997, 4)
        result["held"] = held_retention(model, folder/"stress.jsonl")
    # Same teacher-forced 8192-token retrieval test as TraceLogKV.
    x, y = tasks.batch("dialogue", 8192, 16, random.Random(71000))
    mask = (y[:, :-1] >= tasks.VALUES[0]) & (y[:, :-1] <= tasks.VALUES[-1])
    mask[:, :2048] = False
    scores = {}
    for test in ("intact", "off", "static"):
        if test == "static" and model.key is None:
            continue
        m, _ = load(run / "final.pt")
        if test == "off":
            m.out.weight.zero_()
        if test == "static":
            m.key.weight.zero_()
        m.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = torch.cat([m(block.cuda()).logits.argmax(-1).cpu() for block in x.split(4)])
        hit = pred[:, :-1].eq(y[:, :-1]) & pred[:, 1:].eq(tasks.EOT)
        scores[test] = int((mask & hit).sum())
    result["gold"] = dict(n=int(mask.sum()), **scores)
    save(run/"diagnostics.json", result)
    print(run.name, result["replay_997"], result["gold"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    diagnose(parser.parse_args().run)
