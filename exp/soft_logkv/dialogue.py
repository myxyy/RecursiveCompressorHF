"""Batched greedy dialogue under the existing streaming protocol.

Each pass verifies all drafted answer tokens in one fixed-size block. On
disagreement we keep its incoming state, revise the drafts and try again.
Causality guarantees at least one further token position agrees per pass.
Past blocks are final and never need another speculative forward pass.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from exp.streaming.audit import audit_dialogue
from exp.streaming.in_domain import data, measure
from exp.streaming.tasks import BOS, EOT, KEYS, VALUES
from exp.trace_logkv.audit import recount_dialogue, sha
from exp.trace_logkv.dialogue_eval import _prompts, _rows


class Draft:
    """Keep an unfinished turn across block boundaries, including its first-token NLL."""

    def __init__(self, prompts, length):
        self.source = iter(prompts)
        self.length = length
        self.pos = 1
        self.start = 0
        self.turns = []
        self.done = False

    def block(self, offset, chunk):
        tokens = [BOS] if offset == 0 else []
        spans, ends = [], []
        p = self.pos
        while p < offset + chunk and (self.length is None or p < self.length):
            i = self.start + len(ends)
            if i == len(self.turns):
                prompt = next(self.source, None)
                if prompt is None:
                    break
                self.turns.append([prompt, [VALUES[0], EOT], None])
            prompt, reply, _ = self.turns[i]
            turn = prompt + reply
            if reply[-1] != EOT:
                turn.append(EOT)
            tokens.extend(turn[max(offset-p, 0):])
            first = p + len(prompt) - 1 - offset  # logits predicting the first answer ID
            if first < chunk and first + len(reply) > 0:
                spans.append((i, first))
            p += len(turn)
            ends.append(p)
        tokens = tokens[:chunk]
        return tokens + [BOS] * (chunk - len(tokens)), spans, ends

    def revise(self, proposed, spans):
        changed = False
        for i, first in spans:
            reply = self.turns[i][1]
            left, right = max(0, -first), min(len(reply), len(proposed)-first)
            updated = reply[:left] + proposed[first+left:first+right] + reply[right:]
            if EOT in updated:
                updated = updated[:updated.index(EOT)+1]
            elif len(updated) < 16:
                updated.append(EOT)  # unverified until scored
            if updated != reply:
                changed = True
                self.turns[i][1] = updated
        return changed

    def commit(self, offset, chunk, first_nll, spans, ends):
        for i, first in spans:
            if first >= 0:
                self.turns[i][2] = first_nll[first]
        for end in ends:
            if end > offset + chunk:
                return
            self.pos = end
            self.start += 1
        self.done = self.pos < offset + chunk or self.pos == self.length

    def transcript(self):
        assert self.done and all(t[2] is not None for t in self.turns[:self.start])
        return self.turns[:self.start]


def decode(model, device, prompts, length, chunk):
    streams = [Draft(source, length) for source in prompts]
    offset, state, counts = 0, None, []
    while not all(s.done for s in streams):
        for step in range(1, chunk + 2):
            drafts = [s.block(offset, chunk) for s in streams]
            ids = torch.tensor([d[0] for d in drafts], device=device)
            logits, next_state = model.step(ids, state)
            proposals = logits.argmax(-1).tolist()
            changes = [s.revise(row, spans) for s, row, (_, spans, _) in zip(streams, proposals, drafts)]
            if any(changes):
                continue
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite logits")
            nll = -logits.float().log_softmax(-1).cpu()
            for s, scores, (_, spans, ends) in zip(streams, nll, drafts):
                s.commit(offset, chunk, scores, spans, ends)
            state = next_state
            offset += chunk
            counts.append(step)
            break
        else:
            raise RuntimeError("No causal fixed point within one pass per position")
    return [s.transcript() for s in streams], counts


def run_group(model, device, path, seed, replicas, length, chunk, batch):
    stress = length is None
    summaries, probes, passes = [], [], []
    with path.open("x") as log:
        for base in range(0, replicas, batch):
            group = range(base, min(base+batch, replicas))
            prompts = [_prompts(seed+i, stress) for i in group]
            decoded, counts = decode(model, device, prompts, length, chunk)
            passes.append(counts)
            for i, transcript in zip(group, decoded, strict=True):
                info = dict(replica=i, questions=0, correct=0, model_generated_tokens=0,
                            first_error=None, interrupted=0, fixed_point_passes=max(counts))
                for row in _rows(transcript, i):
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    info["history_tokens"] = row["end"]
                    info["model_generated_tokens"] += len(row["prediction"])
                    info["interrupted"] += row["externally_inserted_eot"]
                    if row["operation"] == "get":
                        info["questions"] += 1
                        info["correct"] += row["correct"]
                        if not row["correct"] and info["first_error"] is None:
                            info["first_error"] = row["start"]
                        if stress and row["turn"] >= len(KEYS)+5500:
                            probes.append(row)
                summaries.append(info)
            print(path.stem, base, "passes per block", counts, flush=True)
    if stress:
        gaps = [p["tokens_since_set"] for p in probes]
        assert len(gaps) == 8 * replicas and min(gaps) >= 32768
        correct = sum(p["correct"] for p in probes)
        return dict(questions=len(probes), correct=correct, accuracy=correct/len(probes),
                    min_gap=min(gaps), max_gap=max(gaps), seed=seed, replicas=replicas,
                    sequential_fallbacks=0, passes_per_block=passes)
    result = dict(replicas=summaries, requested_length=length, seed=seed, mode="free",
                  no_state_resets=True, max_response_tokens=16, temperature=0., passes_per_block=passes)
    checked = audit_dialogue(path, result)

    def counts_between(left, right):
        part = [w for w in checked["windows"] if left < w["end_position"] <= right]
        n = sum(w["questions"] for w in part)
        correct = sum(w["correct"] for w in part)
        return dict(questions=n, correct=correct, accuracy=correct/n if n else None,
                    format_errors=sum(w["turns"]-w["format_correct"] for w in part),
                    interrupted=sum(w["interrupted"] for w in part))

    bounds = [0, 2048, 4096, 8192, 16384, 32768, 65536]
    result["windows"] = {f"{a}-{b}": counts_between(a, b) for a, b in zip(bounds, bounds[1:])}
    result["overall"] = counts_between(0, length)
    result["audit_passed"] = True
    return result


def feedback(model, device, path, replicas, chunk, batch):
    """Rebuild history from emitted replies and replay the chosen greedy path."""
    ids = [[BOS] for _ in range(replicas)]
    slots = [[] for _ in ids]
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            i = row["replica"]
            ids[i].extend(row["prompt"])
            slots[i].extend(range(len(ids[i]), len(ids[i])+len(row["fed"])))
            ids[i].extend(row["fed"])
            if row["externally_inserted_eot"]:
                ids[i].append(EOT)
    changed = 0
    for base in range(0, replicas, batch):
        part = ids[base:base+batch]
        width = ((max(map(len, part))+chunk-1)//chunk)*chunk
        x = torch.tensor([r + [BOS]*(width-len(r)) for r in part], device=device)
        state, pred = None, []
        for block in x.split(chunk, dim=1):
            logits, state = model.step(block, state)
            pred.append(logits.argmax(-1))
        pred = torch.cat(pred, 1)
        for j in range(len(part)):
            pos = torch.tensor(slots[base+j], device=device)
            changed += int((pred[j, pos-1] != x[j, pos]).sum())
    return dict(response_tokens=sum(map(len, slots)), changed=changed, chunk=chunk, batch=batch)


def audit(run):
    run = Path(run)
    folder = run / "dialogue"
    info = json.loads((folder / "summary.json").read_text())
    assert info["checkpoint_sha256"] == sha(run / "final.pt")
    result = info["result"]
    checked = recount_dialogue(folder, result)
    for name in ("free", "stress"):
        assert info["raw_sha256"][name] == sha(folder / (name+".jsonl"))
        assert info["feedback"][name]["changed"] == 0
    assert info["feedback"]["free"]["response_tokens"] == sum(
        row["model_generated_tokens"] for row in result["free"]["replicas"])
    checked.update(feedback=info["feedback"], raw_sha256=info["raw_sha256"],
                   in_domain=result["in_domain"])
    return checked


@torch.inference_mode()
def evaluate(run, chunk=4096, batch=4):
    from .train import load
    checkpoint = run / "final.pt"
    model, meta = load(checkpoint)
    model.cuda().eval()
    device = next(model.parameters()).device
    out = run / "dialogue"
    out.mkdir()
    start = time.monotonic()
    checks, hashes = {}, {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = dict(in_domain=measure(model, data("dialogue", 2048), device))
        for name, seed, replicas, length in [("free", 50000, 4, 65536), ("stress", 60000, 16, None)]:
            path = out / (name + ".jsonl")
            result[name] = run_group(model, device, path, seed, replicas, length, chunk, batch)
            checks[name] = feedback(model, device, path, replicas, chunk, batch)
            if checks[name]["changed"]:
                raise ValueError(f"greedy feedback mismatch: {checks[name]}")
            hashes[name] = sha(path)
    record = dict(task="dialogue", train=meta, checkpoint_sha256=sha(checkpoint), result=result,
                  feedback=checks, raw_sha256=hashes, seconds=time.monotonic()-start,
                  peak_bytes=torch.cuda.max_memory_allocated())
    (out / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    print("late GET", result["free"]["windows"]["32768-65536"], "held", result["stress"]["correct"],
          "elapsed", record["seconds"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for dialogue validation")
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate(args.run, args.chunk, args.batch)
