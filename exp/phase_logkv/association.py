"""Reconstruct latest SETs at each GET and account separately for missing writes."""
import argparse
import json
from pathlib import Path

import torch

from exp.streaming.tasks import BOS, EOT, KEYS, SET
from .copy_eval import sha
from .train import load, save


def history(path):
    sequences = [[BOS] for _ in range(4)]
    last = [[-1]*len(KEYS) for _ in sequences]
    replies = [[] for _ in sequences]
    rows = []
    with path.open() as f:
        for row in map(json.loads, f):
            i, key = row["replica"], KEYS.index(row["key"])
            seq = sequences[i]
            assert len(seq) == row["start"] and row["prompt"][2] == KEYS[key]
            if row["prompt"][1] == SET:
                last[i][key] = len(seq) + 3
            else:
                assert min(last[i]) >= 0
                rows.append((i, last[i].copy(), key, len(seq)+2, row["correct"], len(seq)>=32768))
            seq.extend(row["prompt"])
            replies[i].extend(range(len(seq), len(seq) + len(row["fed"])))
            seq.extend(row["fed"])
            if row["externally_inserted_eot"]:
                seq.append(EOT)
            assert row["end"] == len(seq)
    width = (max(map(len, sequences)) + 4095) // 4096 * 4096
    ids = torch.tensor([seq + [BOS]*(width-len(seq)) for seq in sequences])
    return ids, replies, tuple(map(torch.tensor, zip(*rows)))


def recount(run, raw):
    folder = run / "dialogue"
    ids, replies, (i, positions, key, at, correct, late) = history(folder/"free.jsonl")
    for j, idx in enumerate(replies):
        idx = torch.tensor(idx)
        assert torch.equal(raw["predicted"][j, idx-1], ids[j, idx])
    slots = raw["write"][i[:, None], positions]
    read = raw["read"][i, at]
    assert (slots >= -1).all() and (slots < 32).all() and (read >= 0).all() and (read < 32).all()
    own = slots.gather(1, key[:, None]).squeeze(-1)
    shared = ((slots == own[:, None]).sum(-1) > 1) & (own >= 0)
    matched = (own == read)
    distinct = (1 + (slots.sort(-1).values.diff(dim=-1) != 0).sum(-1)
                - (slots < 0).any(-1).long())
    summary = json.loads((folder / "summary.json").read_text())["result"]["free"]
    result = {}
    for name, use, stats in (("overall", torch.ones_like(late), summary["overall"]),
                             ("late", late, summary["windows"]["32768-65536"])):
        def counts(mask):
            return dict(n=int((mask & use).sum()), correct=int((mask & correct & use).sum()),
                        match=int((mask & matched & use).sum()))
        groups = dict(shared=counts(shared), unique=counts(~shared & (own >= 0)), missing=counts(own < 0))
        assert sum(x["n"] for x in groups.values()) == stats["questions"]
        assert sum(x["correct"] for x in groups.values()) == stats["correct"]
        result[name] = dict(groups=groups, distinct_sum=int(distinct[use].sum()),
                            n=stats["questions"], matched=int((matched & use).sum()))
    return result


def audit(run):
    folder = run / "dialogue"
    record = json.loads((folder/"association.json").read_text())
    assert record["checkpoint_sha256"] == sha(run/"final.pt")
    assert record["history_sha256"] == sha(folder/"free.jsonl")
    assert record["raw_sha256"] == sha(folder/"association.pt")
    result = recount(run, torch.load(folder/"association.pt", weights_only=True, map_location="cpu"))
    assert result == record["result"]
    return result


@torch.inference_mode()
def evaluate(run):
    folder = run / "dialogue"
    path = folder/"association.pt"
    if path.exists():
        raise FileExistsError(path)
    ids, _, _ = history(folder/"free.jsonl")
    model, meta = load(run/"final.pt")
    model.cuda()
    assert meta["task"] == "dialogue"
    state, outputs, writes, reads = None, [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in ids.split(4096, 1):
            diag = []
            logits, state = model.step(batch.cuda(), state, diag)
            u, r = diag[0]
            value, slot = u.max(-1)
            outputs.append(logits.argmax(-1).cpu())
            writes.append(slot.masked_fill(value == 0, -1).to(torch.int8).cpu())
            reads.append(r.argmax(-1).to(torch.int8).cpu())
    raw = dict(predicted=torch.cat(outputs, 1).to(torch.int8), write=torch.cat(writes, 1),
               read=torch.cat(reads, 1))
    result = recount(run, raw)
    torch.save(raw, path)
    save(folder/"association.json", dict(result=result, checkpoint_sha256=sha(run/"final.pt"),
         history_sha256=sha(folder/"free.jsonl"), raw_sha256=sha(path)))
    print(run.name, result["late"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    for run in args.runs:
        evaluate(run)
