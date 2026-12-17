"""Exact repeated-blank shortcut for single-token CPU FP32 FFN inference.

For a deterministic blank transition F, if F(s) == s bit for bit, then
F**k(s) == s for every positive integer k. Each row can thus spend a different
number of further blanks in that state. Only the ten answer tokens are scored.
No claim about bitwise equivalence with chunked, BF16 or GPU computations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from exp.copying.task import BLANK, MARKER, MARKER_LEN, MEMORY_LEN
from .train import ROOT, restore

T = 2**30
N = 256
SEED = 580165
LIMIT = 4
SHORT = 17


def snapshot(state):
    """Immutable deep copy. Compare every scalar bit, including the sign of zero."""
    if isinstance(state, torch.Tensor):
        if state.device.type != "cpu" or not torch.isfinite(state).all():
            raise ValueError("Expected finite CPU state")
        return state.dtype, tuple(state.shape), state.numpy().tobytes()
    if isinstance(state, (tuple, list)):
        return type(state), tuple(map(snapshot, state))
    if state is not None:
        raise TypeError(f"Unexpected inference state {type(state)}")
    return None


def examples(task):
    generator = torch.Generator().manual_seed(SEED)
    digits = torch.randint(1, MARKER, (N, MEMORY_LEN), generator=generator)
    stop = T + MEMORY_LEN - 1
    if task == "copying":
        positions = torch.arange(MEMORY_LEN).repeat(N, 1)
    elif task == "selective":
        rng = random.Random(SEED)
        positions = torch.tensor([sorted(rng.sample(range(stop), MEMORY_LEN)) for _ in range(N)])
    else:
        raise ValueError(task)
    bounds = torch.cat((torch.full((N, 1), -1), positions, torch.full((N, 1), stop)), 1)
    gaps = bounds.diff(dim=1) - 1
    if not ((gaps >= 0).all() and (gaps.sum(1) == T - 1).all()):
        raise ValueError("Invalid scattered positions")
    return digits, gaps


def materialize(digits, short_gaps):
    """Build a tractable control that replaces every nonempty gap by SHORT blanks."""
    positions = short_gaps[:, :-1].cumsum(1) + torch.arange(MEMORY_LEN)
    width = short_gaps.sum(1) + MEMORY_LEN
    if not (width == width[0]).all():
        raise ValueError("Control must be rectangular")
    x = torch.full((len(digits), int(width[0]) + MARKER_LEN), BLANK)
    x.scatter_(1, positions, digits)
    x[:, -MARKER_LEN:] = MARKER
    return x


@torch.inference_mode()
def evaluate(model, task):
    digits, gaps = examples(task)
    control = materialize(digits, (gaps > 0).long() * SHORT)
    proof = dict(task=task, examples=N, horizon=T, tokens_per_example=T+MEMORY_LEN+MARKER_LEN-1,
                 input_sha256=hashlib.sha256(digits.numpy().tobytes()+gaps.numpy().tobytes()).hexdigest(),
                 min_nonempty_gap=int(gaps[gaps > 0].min()), verified=0, unresolved=N,
                 fixed_after=[], control_tokens=control.size(1))
    blank = digits.new_full((N,), BLANK)
    marker = digits.new_full((N,), MARKER)
    state = None
    for i, gap in enumerate(gaps.unbind(1)):
        if gap.any():
            # A batched proof needs every row to reach this same transition count
            # before any of the rows exhausts its blank interval.
            for step in range(1, min(LIMIT, int(gap.min()))+1):
                before = snapshot(state)
                _, state = model.predict(blank, state)
                if before == snapshot(state):
                    proof["fixed_after"].append(step)
                    break
            else:
                return dict(proof, unresolved_gap=i)
        if i < MEMORY_LEN:
            _, state = model.predict(digits[:, i].contiguous(), state)
    outputs = []
    for _ in range(MARKER_LEN):
        scores, state = model.predict(marker, state)
        outputs.append(scores)
    # Compare with serial inference over every token of the short control,
    # including all eleven marker logits and the complete terminal state.
    reference = None
    for i, token in enumerate(control.unbind(1)):
        scores, reference = model.predict(token.contiguous(), reference)
        if i >= control.size(1) - MARKER_LEN:
            if snapshot(scores) != snapshot(outputs[i-control.size(1)]):
                raise ArithmeticError("Marker logits differ from the materialized control")
    if snapshot(reference) != snapshot(state):
        raise ArithmeticError("Final state differs from the materialized control")
    answers = torch.stack(outputs[1:], 1).argmax(-1)
    hit = answers.eq(digits)
    return dict(proof, verified=N, unresolved=0, control_bitwise_equal=True,
                evaluated_per_example=sum(proof["fixed_after"])+MEMORY_LEN+MARKER_LEN,
                exact=int(hit.all(1).sum()), digits=int(hit.sum()), total_digits=hit.numel(),
                answers_sha256=hashlib.sha256(answers.numpy().tobytes()).hexdigest())


def run(root, seeds):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in seeds:
        path = root/f"selective-ffn-{seed}"/"sync"
        model = restore(path).float().eval()
        digest = hashlib.sha256((path/"final.pt").read_bytes()).hexdigest()
        for task in ("copying", "selective"):
            row = dict(seed=seed, weights_sha256=digest, **evaluate(model, task))
            rows.append(row)
            print(seed, task, "verified", row["verified"], "exact", row.get("exact"),
                  "fixed_after", row["fixed_after"], flush=True)
    return dict(torch=str(torch.__version__), precision="cpu-fp32", method="predict-fixed-point",
                input_seed=SEED, limit=LIMIT, control_gap=SHORT, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(4)))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = run(args.root, args.seeds)
    with (args.output or args.root/"blank.json").open("x") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")
