"""Reconstruct slot choice and leakage from the actual free and held dialogues.

At each free GET the snapshot contains one dominant SET-value slot per key,
using its latest SET, even when overwritten by unrelated writes since then.
Ties use the first maximum as in the previous study. A SET value is the
payload position in the user SET prompt. Every other position, including
a model-generated GET answer, belongs to the non-value group.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch

from exp.soft_logkv.diagnose import held_retention
from exp.soft_logkv.dialogue import feedback
from exp.soft_logkv.probe import initial_writes
from exp.streaming.tasks import BOS, EOT, KEYS, SET, GET
from exp.trace_logkv.audit import sha

CHUNK = 4096
KEY_INDEX = {key: i for i, key in enumerate(KEYS)}


def collisions(slots, queried):
    """Report any collision per snapshot, colliding pairs, affected keys and queries."""
    n, k = slots.shape
    assert n and k > 1 and queried.shape == (n,)
    distinct = 1 + slots.sort(-1).values.diff(dim=-1).ne(0).sum(-1)
    duplicates = (slots[:, :, None] == slots[:, None]).sum(-1) - 1
    shared = duplicates > 0
    return dict(
        n=n, mean_distinct=float(distinct.double().mean()), median_distinct=median(distinct.tolist()),
        collisions=int((distinct < k).sum()), collision_rate=float((distinct < k).sum())/n,
        pair_collisions=int(duplicates.sum())//2, pair_collision_rate=float(duplicates.sum())/(n*k*(k-1)),
        key_collision_rate=float(shared.sum())/(n*k),
        queried_collision_rate=float(shared[torch.arange(n), queried].sum())/n,
        per_key_collisions=shared.sum(0).tolist(),
    )


def _mass(weights):
    return dict(tokens=len(weights), total=float(weights.sum()), mean=float(weights.mean()),
                nonzero=int(weights.count_nonzero()))


def free_metrics(writes, reads, histories, events, keys=KEYS):
    """Summarize gated write masses, and the latest 16 SET locations before each GET."""
    snapshots, query, target_reads, event_weights, non_value = [], [], [], [], []
    offset = 0
    for i, turns in enumerate(events):
        last = [-1]*len(keys)
        positions = []
        for key, is_set, pos in turns:
            if is_set:
                last[key] = offset + len(positions)
                positions.append(pos)
            else:
                assert min(last) >= 0
                snapshots.append(last.copy())
                query.append(key)
                target_reads.append(reads[i, pos])
        offset += len(positions)
        event_weights.append(writes[i, positions])
        mask = torch.ones(len(histories[i]), dtype=torch.bool)
        mask[positions] = False
        non_value.append(writes[i, :len(mask)][mask].double().sum(-1))
    weights = torch.cat(event_weights).double()
    non_value = torch.cat(non_value)
    assert weights.isfinite().all() and non_value.isfinite().all()
    maxima, slots = weights.max(-1)
    assigned = slots[torch.tensor(snapshots)]
    queried = torch.tensor(query)
    result = collisions(assigned, queried)
    matches = torch.stack(target_reads).argmax(-1) == assigned[torch.arange(len(query)), queried]
    result.update(keys=list(keys), same=int(matches.sum()), read_match_rate=float(matches.sum())/len(query),
                  sets=len(weights), median_strength=median(maxima.tolist()),
                  mean_active_slots=float(weights.count_nonzero())/len(weights),
                  ties=int(((weights == maxima[:, None]).sum(-1)>1).sum()),
                  zero_writes=int(maxima.eq(0).sum()))
    return result, dict(value=_mass(weights.sum(-1)), non_value=_mass(non_value))


def free_replay(model, path, device):
    """Replay all four histories and independently recheck their greedy output positions."""
    histories = [[BOS] for _ in range(4)]
    events, replies = ([[] for _ in histories] for _ in range(2))
    with path.open() as f:
        for row in map(json.loads, f):
            i, prompt = row["replica"], row["prompt"]
            seq = histories[i]
            assert len(seq) == row["start"] and prompt[1] in (SET, GET)
            is_set = prompt[1] == SET
            events[i].append((KEY_INDEX[prompt[2]], is_set, len(seq)+(3 if is_set else 2)))
            seq.extend(prompt)
            replies[i].extend(range(len(seq), len(seq)+len(row["fed"])))
            seq.extend(row["fed"])
            if row["externally_inserted_eot"]:
                seq.append(EOT)
            assert row["end"] == len(seq)
    width = ((max(map(len, histories))+CHUNK-1)//CHUNK)*CHUNK
    x = torch.tensor([s+[BOS]*(width-len(s)) for s in histories], device=device)
    state, diag, pred = None, [], []
    for block in x.split(CHUNK, 1):
        logits, state = model.step(block, state, diag=diag)
        pred.append(logits.argmax(-1))
    predicted = torch.cat(pred, 1).cpu()
    for i, indices in enumerate(replies):
        pos = torch.tensor(indices)
        assert torch.equal(predicted[i, pos-1], torch.tensor(histories[i])[pos])
    writes, reads = (torch.cat(parts, 1).cpu() for parts in zip(*diag))
    return free_metrics(writes, reads, histories, events)


class _WatchWrites:
    """Capture only the 8 held columns during the previous study's replay."""

    def __init__(self, model, slots):
        self.model = model
        self.slots = slots
        self.parts = []

    def step(self, ids, state, diag):
        output = self.model.step(ids, state, diag=diag)
        if state is None:
            self.parts.append([])
        base = 4*(len(self.parts)-1)
        assert len(ids) == 4
        slot = self.slots[base:base+4, None, :].to(ids.device)
        values = diag[-1][0].gather(-1, slot.expand(-1, ids.size(1), -1))
        self.parts[-1].append(values.cpu())
        return output


def split_survival(other, value):
    """Separate decay by position type on the same dominant slot, excluding both endpoints."""
    result = {}
    for label, select in (("value", value), ("non_value", ~value)):
        x = other[select].double()
        result[label+"_writes"] = int(x.count_nonzero())
        result[label+"_mass"] = float(x.sum())
        result[label+"_survival"] = float((1-x).prod())
    return result


def held_metrics(model, path, initial):
    """Enrich the historical diagnostics with key IDs, collisions and overwrite sources."""
    payloads, queries = ([[] for _ in range(16)] for _ in range(2))
    with path.open() as f:
        for row in map(json.loads, f):
            i, key = row["replica"], KEY_INDEX[row["key"]]
            if row["operation"] == "set":
                payloads[i].append(row["start"]+3)
            elif row["turn"] >= len(KEYS)+5500:
                queries[i].append((key, row["start"]+2, row["correct"]))
    slots = torch.tensor([[initial["top"][i][k] for k, _, _ in qs] for i, qs in enumerate(queries)])
    assert slots.shape == (16, 8)
    watch = _WatchWrites(model, slots)
    observations = held_retention(watch, path)
    assert len(observations) == 128 and len(watch.parts) == 4
    for group, parts in enumerate(watch.parts):
        history = torch.cat(parts, 1)
        for j, writes in enumerate(history):
            i = 4*group+j
            value = torch.zeros(len(writes), dtype=torch.bool)
            value[payloads[i]] = True
            for p, (k, b, correct) in enumerate(queries[i]):
                obs = observations[8*i+p]
                a = payloads[i][k]  # each held key has exactly one SET, in initialization order
                assert float(writes[a, p]) == obs["strength"]
                slot = int(slots[i, p])
                obs.update(replica=i, key=KEYS[k], slot=slot, correct=correct,
                           collided=initial["top"][i].count(slot)>1,
                           **split_survival(writes[a+1:b, p], value[a+1:b]))
                assert obs["later_writes"] == obs["value_writes"] + obs["non_value_writes"]
                assert math.isclose(obs["survival"], obs["value_survival"]*obs["non_value_survival"],
                                    rel_tol=1.e-10, abs_tol=1.e-300)
    return observations


@torch.inference_mode()
def diagnose(run):
    from .train import load
    checkpoint = run / "final.pt"
    model, _ = load(checkpoint)
    model.cuda().eval()
    folder = run / "dialogue"
    free, stress = folder / "free.jsonl", folder / "stress.jsonl"
    info = json.loads((folder / "summary.json").read_text())
    result = dict(checkpoint_sha256=sha(checkpoint),
                  raw_sha256=dict(free=sha(free), stress=sha(stress)))
    assert all(info[k] == v for k, v in result.items())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        initial = result["initial"] = initial_writes(model, stress)
        result["held"] = held_metrics(model, stress, initial)
        result["midstream"], result["leakage"] = free_replay(model, free, "cuda")
        result["replay_997"] = feedback(model, "cuda", free, 4, 997, 4)
    assert result["midstream"]["n"] == info["result"]["free"]["overall"]["questions"]
    assert sum(x["correct"] for x in result["held"]) == info["result"]["stress"]["correct"]
    (run/"diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(run.name, "initial", initial["median_distinct"], "midstream", result["midstream"]["mean_distinct"],
          "collisions", result["midstream"]["collision_rate"], "replay", result["replay_997"], flush=True)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled for verification")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    diagnose(parser.parse_args().run)
