"""Paired FP32 copy probes with the streams and chunking of the prior ablation."""
import json

import torch

from exp.ablate_logkv import confirm, evaluate as old
from exp.ablate_logkv.train import ROOT as ABLATION
from exp.ablate_logkv.transfer import sha
from exp.sync_logkv.stress import Stress, recount
from exp.sync_logkv.train import digest


# Same ten digits in both layouts at each of the two horizons. Short inputs
# are fresh, the remaining examples exactly replay the historical holdouts.
_SHORT = Stress(1900773, 256, 10, 128, [(10, 0, 0)])
CASES = {
    "copying_short": _SHORT,
    "selective_short": _SHORT,
    **old.EXTENDED,
    **{name: old.SHORT[name] for name in ("interrupt", "wait", "capacity")},
    **confirm.CASES,
}


def _examples(name, case):
    layout = "copying" if name == "copying_short" else name
    chunk = 997 if name in confirm.CASES else old.CHUNK
    return (*old.examples(layout, case), chunk)


def _score(case, x, target, positions, chunk, answer):
    """Score only the requested digits, omitting pauses and canceled suffixes."""
    if answer.shape != target.shape or answer.dtype != torch.uint8 or answer.max() >= 10:
        raise ValueError("Expected one predicted token ID per requested digit")
    row = recount(case, answer, target)
    requests = case.batch * len(case.turns)
    exact = sum(row["by_turn"])
    row.update(requests=requests, request_exact=exact, series_accuracy=row["all_exact"]/row["n"],
               request_accuracy=exact/requests, digit_accuracy=row["correct"]/row["digits"],
               seed=case.seed, horizon=case.horizon, memory_length=case.length,
               series_length=x.size(1), requests_per_series=len(case.turns), chunk=chunk,
               batch=old.BATCH, input_sha256=sha(x), target_sha256=sha(target),
               positions_sha256=sha(positions), prediction_sha256=sha(answer))
    return row


@torch.inference_mode()
def evaluate(model, device, *, answers=None):
    """Use a fresh cache per independent batch and carry it through all turns."""
    device = torch.device(device)
    model.to(device=device, dtype=torch.float32).eval()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        results = {}
        with torch.autocast(device.type, enabled=False):
            for name, case in CASES.items():
                x, target, positions, chunk = _examples(name, case)
                pred = old.predict(model, x, chunk, old.BATCH).index_select(1, positions)
                results[name] = _score(case, x, target, positions, chunk, pred)
                if answers is not None:
                    answers[name] = pred.clone()
        return results
    finally:
        torch.set_float32_matmul_precision(precision)


def archive(seed, root=ABLATION):
    """Recount stored single-head answers for all but the two fresh short cases."""
    results = {}
    for suite, key in (("eval", "predictions_sha256"), ("confirm", "answers_sha256")):
        folder = root / suite / f"cut-full-{seed}"
        meta = json.loads((folder/"summary.json").read_text())
        path = folder/"answers.pt"
        if meta["seed"] != seed or meta[key] != digest(path):
            raise ValueError(f"Invalid archived predictions at {path}")
        saved = torch.load(path, weights_only=True, map_location="cpu")
        for name, case in CASES.items():
            if name.endswith("_short") or (name in confirm.CASES) != (suite == "confirm"):
                continue
            x, target, positions, chunk = _examples(name, case)
            row = _score(case, x, target, positions, chunk, saved[name])
            if (chunk, old.BATCH) != (meta["chunk"], meta["batch"]) or any(
                    row[k] != v for k, v in meta["rows"][name].items()):
                raise ValueError(f"Inconsistent historical copy metrics for {name}")
            results[name] = row
    return results
