"""Historical PCFG protocol, with a CPU recount of the unmasked free run."""
import hashlib
import json
import math
from pathlib import Path

import torch

from exp.streaming.audit import audit_pcfg
from exp.streaming.diversity import analyze
from exp.streaming.evaluate import pcfg
from exp.streaming.in_domain import data, measure
from exp.streaming.summarize import window_metrics


BOUNDS = (0, 2048, 4096, 8192, 16384, 32768, 65536)
SEED = 50000
REPLICAS = 4


def _summary(out, raw):
    path = out / "free.jsonl"
    audit = audit_pcfg(path, raw)
    windows = audit["windows"]
    assert [w["end_position"] for w in windows] == list(range(1024, BOUNDS[-1] + 1, 1024))

    def span(start, stop):
        # A sentence belongs to the window containing its END token.
        part = [w for w in windows if start < w["end_position"] <= stop]
        row = window_metrics("pcfg", part, "free")
        assert row["model_tokens"] == REPLICAS * (stop - start)
        for key in ("model_legal_tokens", "parseable_prefixes", "immediate_repeated_sentences",
                    "invalid_probability_sum", "sentence_tokens_sum"):
            row[key] = sum(w.get(key, 0) for w in part)
        row["unfinished_sentence_lengths"] = raw["windows"][stop // 1024 - 1]["unfinished_sentence_lengths"]
        return row

    history = torch.load(out / "free.pt", map_location="cpu", weights_only=True)["history"]
    streams = analyze(history)
    tail = [w for s in streams for w in s["windows"] if w["end_position"] > 32768]
    return dict(
        **{k: v for k, v in raw.items() if k != "windows"},
        windows={f"{a}-{b}": span(a, b) for a, b in zip(BOUNDS, BOUNDS[1:])},
        overall=span(0, BOUNDS[-1]),
        late_periodic=[s["late_periodic"] for s in streams],
        late_distinct_4=sum(w["distinct_4"] for w in tail)/len(tail) if tail else None,
        late_entropy_bits=sum(w["entropy_bits"] for w in tail)/len(tail) if tail else None,
        history_sha256=audit["history_sha256"],
        log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        audit_passed=True,
    )


@torch.inference_mode()
def evaluate_pcfg(model, out: Path) -> dict:
    """Sample one batch of four continuous streams using the historical sampler."""
    model.eval()
    device = next(model.parameters()).device
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        domain = measure(model, data("pcfg", 2048), device)
        raw = pcfg(model, BOUNDS[-1], REPLICAS, SEED, "free", out / "free.jsonl", device)
    raw.update(seed=SEED, requested_length=BOUNDS[-1], mode="free")
    return dict(in_domain=domain, free=_summary(out, raw))


def recount_pcfg(out: Path, result: dict) -> dict:
    """Replay tokens on CPU. Logit-derived probabilities and NLL are range-checked."""
    domain = result["in_domain"]
    assert domain["tokens"] == 32 * 2048 and 0 <= domain["token_correct"] <= domain["tokens"]
    assert math.isfinite(domain["nll"]) and domain["nll"] >= 0
    assert domain["nll"] == domain["nll_sum"] / domain["tokens"]
    assert 0 <= domain["illegal_probability"] <= 1
    assert domain["illegal_probability"] == domain["illegal_probability_sum"] / domain["tokens"]
    windows = [json.loads(line) for line in (out / "free.jsonl").read_text().splitlines()]
    raw = dict(windows=windows, first_error=windows[-1]["first_error"],
               generated_model_tokens=REPLICAS * BOUNDS[-1],
               total_history_tokens=REPLICAS * (BOUNDS[-1] + 1),
               replicas=REPLICAS, temperature=1., no_grammar_mask=True, no_state_resets=True,
               seed=SEED, requested_length=BOUNDS[-1], mode="free")
    free = _summary(out, raw)
    assert free == result["free"]
    return free
