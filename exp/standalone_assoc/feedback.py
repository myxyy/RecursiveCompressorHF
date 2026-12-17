"""SET/GET with exactly two unmasked greedy tokens fed back on every turn.

Even malformed answers occupy both slots. This keeps the prompt schedule
identical across models, unlike the historical variable-length EOT protocol.
"""
from functools import lru_cache
import hashlib

import torch

from exp.streaming.tasks import BOS, EOT, GET, OK, VALUES, Dialogue


@lru_cache(maxsize=2)
def _draft(seed, streams, length):
    """Cache CPU inputs and a separate score sheet for fully contained turns."""
    ids, slots, turns = [], [], []
    for row in range(streams):
        env = Dialogue(seed + row)
        tokens, mask = [BOS], [False]
        while len(tokens) < length:
            start = len(tokens)
            prompt, answer, _ = env.next_turn()
            tokens.extend(prompt)
            mask.extend([False] * len(prompt))
            if len(tokens) + 2 <= length:
                turns.append((row, start, len(tokens), answer[0]))
            tokens.extend([VALUES[0] if prompt[1] == GET else OK, EOT])
            mask.extend([True, True])
        ids.append(tokens[:length])
        slots.append(mask[:length])
    return torch.tensor(ids), torch.tensor(slots, dtype=torch.bool), torch.tensor(
        turns, dtype=torch.long).reshape(-1, 4)


def _decode(model, ids, slots, chunk, max_passes):
    """Revise drafts in place. Model.step must leave its incoming state intact."""
    state, passes = None, []
    for start in range(0, ids.size(1), chunk):
        block = ids[:, start:start + chunk]
        mask = slots[:, start:start + chunk]
        for attempt in range(1, max_passes + 1):
            logits, next_state = model.step(block, state)
            # Column zero is BOS or already verified by the preceding block.
            predicted = logits[:, :-1].argmax(-1)
            updated = torch.where(mask[:, 1:], predicted, block[:, 1:])
            if torch.equal(updated, block[:, 1:]):
                # Causality certifies every reply by induction. Only this pass
                # supplies state and the prediction across the block boundary.
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite dialogue logits")
                end = start + block.size(1)
                if end < ids.size(1):
                    ids[:, end] = torch.where(slots[:, end], logits[:, -1].argmax(-1),
                                              ids[:, end])
                state = next_state
                passes.append(attempt)
                break
            block[:, 1:] = updated
        else:
            return start, passes + [max_passes]
    return ids.size(1), passes


def _score(ids, turns, lo, hi):
    row, start, pos, target = turns.T
    window = (lo <= start) & (start < hi)
    get, put = window & (target != OK), window & (target == OK)
    first = ids[row, pos]
    correct, valid = first == target, (VALUES[0] <= first) & (first <= VALUES[-1])
    eot = ids[row, pos + 1] == EOT
    result = dict(get_count=int(get.sum()), set_count=int(put.sum()))
    for name, hits in (("value", correct), ("eot", eot), ("exact", correct & eot),
                       ("format", valid & eot), ("set_exact", correct & eot)):
        group = put if name == "set_exact" else get
        n = int(group.sum())
        count = int((hits & group).sum())
        result[name + "_correct"] = count
        result[name + "_accuracy"] = count / n if n else None
    return result


@torch.inference_mode()
def evaluate(model, device, *, streams=16, length=65536, chunk=4096, seed=50000, max_passes=12):
    """Score a model in eval mode on independent streams seeded consecutively.

    All / early / late count turns by prompt start in [0, length), [0, 2048)
    and [length // 2, length). GET metrics cover value, second-slot EOT,
    exact pair and valid format (any value then EOT). SET exact requires
    OK then EOT. On a pass limit, none of the windows is scored. The last
    entry of passes_per_block then describes the failed block.
    """
    if min(streams, length, chunk, max_passes) < 1:
        raise ValueError("streams, length, chunk and max_passes must be positive")
    device = torch.device(device)
    draft, slots, turns = _draft(seed, streams, length)
    ids = draft.to(device, copy=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        verified, passes = _decode(model, ids, slots.to(device), chunk, max_passes)
    result = dict(protocol="fixed_two_greedy", seed=seed, streams=streams, length=length,
                  chunk=chunk, max_passes=max_passes, converged=verified == length,
                  verified_tokens_per_stream=verified, passes_per_block=passes,
                  all=None, early=None, late=None)
    if verified == length:
        ids = ids.cpu()
        result.update(all=_score(ids, turns, 0, length), early=_score(ids, turns, 0, 2048),
                      late=_score(ids, turns, length // 2, length),
                      transcript_sha256=hashlib.sha256(ids.byte().numpy().tobytes()).hexdigest())
    return result
