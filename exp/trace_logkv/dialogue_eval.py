"""Greedy SET/GET evaluation with parallel, causally verified decoding."""
import json
import random
from pathlib import Path

import torch

from exp.streaming.audit import audit_dialogue
from exp.streaming.in_domain import data, measure
from exp.streaming.tasks import ASSISTANT, BOS, EOT, GET, KEYS, OK, SET, USER, VALUES, Dialogue


def _prompts(seed, stress):
    if not stress:
        env = Dialogue(seed)
        while True:
            yield env.next_turn()[0]  # discard oracle answers
    rng = random.Random(seed)
    held = rng.sample(KEYS, 8)
    active = [key for key in KEYS if key not in held]
    for key in KEYS:
        yield [USER, SET, key, rng.choice(VALUES), EOT, ASSISTANT]
    # With even one response token per turn, the gap is >= 5500 * 6.
    for _ in range(5500):
        key = rng.choice(active)
        if rng.random() < .5:
            yield [USER, SET, key, rng.choice(VALUES), EOT, ASSISTANT]
        else:
            yield [USER, GET, key, EOT, ASSISTANT]
    for key in held:
        yield [USER, GET, key, EOT, ASSISTANT]


def _fixed_point(model, prompts, length, device, chunk=4096, max_passes=12):
    """Solve for a greedy transcript, with variable-length replies.

    All turns start from the same arbitrary draft. No gold answers are used.
    Every candidate ID, including EOT, must match its unmasked next-token
    argmax. By causality, agreement everywhere certifies the greedy transcript
    by induction, even when a previous draft had the wrong turn boundaries.
    """
    prompts = iter(prompts)
    turns, replies = [], []
    for iteration in range(1, max_passes + 1):
        tokens, slots, starts = [BOS], [], []
        n = 0
        while not length or len(tokens) < length:
            if n == len(turns):
                prompt = next(prompts, None)
                if prompt is None:
                    break
                turns.append(prompt)
                replies.append([VALUES[0], EOT])
            tokens.extend(turns[n])
            starts.append(len(slots))
            slots.extend(range(len(tokens), len(tokens)+len(replies[n])))
            tokens.extend(replies[n])
            if replies[n][-1] != EOT:  # 16-token cap, as in _sequential
                tokens.append(EOT)
            n += 1
        ids = torch.tensor([tokens], device=device)
        positions = torch.tensor(slots, device=device)
        state, pieces = None, []
        for block in ids.split(chunk, dim=1):
            logits, state = model.step(block, state)
            pieces.append(logits[0])
        scores = torch.cat(pieces)[positions - 1]
        proposed = scores.argmax(-1)
        if torch.equal(ids[0, positions], proposed):
            if not torch.isfinite(scores).all():
                raise FloatingPointError("nonfinite dialogue logits")
            nll = -scores[starts].float().log_softmax(-1).cpu()
            return zip(turns[:n], replies[:n], nll, strict=True), iteration
        predicted = proposed.tolist()
        for i, start in enumerate(starts):
            row = predicted[start:start+len(replies[i])]
            if EOT in row:
                row = row[:row.index(EOT)+1]
            elif len(row) < 16:
                row.append(EOT)  # unverified draft, re-score it next pass
            replies[i] = row
    return None


def _sequential(model, prompts, length, device):
    """Reference path for non-convergence or responses of nonstandard length."""
    state, pos = None, 0

    def consume(tokens):
        nonlocal state, pos
        logits, state = model.step(torch.tensor([tokens], device=device), state)
        pos += len(tokens)
        return logits[0, -1]

    consume([BOS])
    for prompt in prompts:
        logits = consume(prompt)
        nll = -logits.float().log_softmax(-1).cpu()
        reply = []
        for _ in range(16):
            token = int(logits.argmax())
            reply.append(token)
            logits = consume([token])
            if token == EOT:
                break
        if reply[-1] != EOT:
            consume([EOT])
        yield prompt, reply, nll
        if length and pos >= length:
            break


def _rows(transcript, replica):
    """Score after decoding. Only user SET prompts affect the reference state."""
    state, last_set, last_correct, last_turn = {}, {}, {}, {}
    pos = 1
    for turn, (prompt, reply, nll) in enumerate(transcript):
        start, op, key = pos, prompt[1], prompt[2]
        gap = start - last_set[key] if key in last_set else None
        support = start - last_correct[key] if key in last_correct else None
        if op == SET:
            state[key] = prompt[3]
            last_turn[key] = turn
            last_set[key] = last_correct[key] = start + len(prompt)
        target = [OK if op == SET else state[key], EOT]
        interrupted = reply[-1] != EOT
        pos += len(prompt) + len(reply) + int(interrupted)
        if op == GET and reply == target:
            last_correct[key] = pos
        yield dict(replica=replica, turn=turn, key=key, start=start, end=pos,
                   operation="set" if op == SET else "get", prompt=prompt, target=target,
                   prediction=reply, fed=reply, correct=reply == target,
                   first_token_nll=float(nll[target[0]]), tokens_since_set=gap,
                   tokens_since_correct_support=support, turns_since_set=turn-last_turn[key],
                   externally_inserted_eot=interrupted, injected_error=False)


def _run(model, device, path, seed, replicas, length=None, max_passes=12):
    stress = length is None
    summaries, probes = [], []
    with path.open("x") as log:
        for r in range(replicas):
            decoded = _fixed_point(model, _prompts(seed+r, stress), length, device,
                                   max_passes=max_passes)
            if decoded is None:
                transcript = _sequential(model, _prompts(seed+r, stress), length, device)
                passes = None
            else:
                transcript, passes = decoded
            summary = dict(replica=r, questions=0, correct=0, model_generated_tokens=0,
                           first_error=None, interrupted=0, fixed_point_passes=passes)
            for row in _rows(transcript, r):
                log.write(json.dumps(row, allow_nan=False) + "\n")
                summary["history_tokens"] = row["end"]
                summary["model_generated_tokens"] += len(row["prediction"])
                summary["interrupted"] += row["externally_inserted_eot"]
                if row["operation"] == "get":
                    summary["questions"] += 1
                    summary["correct"] += row["correct"]
                    if not row["correct"] and summary["first_error"] is None:
                        summary["first_error"] = row["start"]
                    if stress and row["turn"] >= len(KEYS) + 5500:
                        probes.append(row)
            summaries.append(summary)
    if stress:
        gaps = [p["tokens_since_set"] for p in probes]
        if len(probes) != 8 * replicas or min(gaps) < 32768:
            raise ValueError("incomplete silent-key probe")
        correct = sum(p["correct"] for p in probes)
        return dict(questions=len(probes), correct=correct, accuracy=correct/len(probes),
                    min_gap=min(gaps), max_gap=max(gaps), seed=seed, replicas=replicas,
                    sequential_fallbacks=sum(s["fixed_point_passes"] is None for s in summaries))

    result = dict(replicas=summaries, requested_length=length, seed=seed, mode="free",
                  no_state_resets=True, max_response_tokens=16, temperature=0.)
    audit = audit_dialogue(path, result)

    def counts(start, end):
        windows = [w for w in audit["windows"] if start < w["end_position"] <= end]
        questions = sum(w.get("questions", 0) for w in windows)
        correct = sum(w.get("correct", 0) for w in windows)
        return dict(questions=questions, correct=correct, accuracy=correct/questions if questions else None,
                    format_errors=sum(w["turns"]-w["format_correct"] for w in windows),
                    interrupted=sum(w["interrupted"] for w in windows))

    bounds = [0, 2048, 4096, 8192, 16384, 32768, 65536]
    result["windows"] = {f"{a}-{b}": counts(a, b) for a, b in zip(bounds, bounds[1:])}
    result["overall"] = counts(0, ((length + 1023) // 1024) * 1024)
    result["audit_passed"] = True
    return result


@torch.inference_mode()
def evaluate_dialogue(model, out: Path, max_passes=12) -> dict:
    """Score fixed in-domain batches, four historical streams and silent keys."""
    device = next(model.parameters()).device
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return dict(in_domain=measure(model, data("dialogue", 2048), device),
                    free=_run(model, device, out / "free.jsonl", 50000, 4, 65536, max_passes),
                    stress=_run(model, device, out / "stress.jsonl", 60000, 16,
                                max_passes=max_passes))
