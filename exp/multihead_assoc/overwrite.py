"""CPU FP32 write diagnostics on the original H2 seed 0 many-request holdout."""
import argparse
import json
from pathlib import Path

import torch

from exp.sync_logkv.train import digest
from . import copy_eval, factory, intervene


def _features(model, ids, chunk):
    """Reproduce PhaseLogKV._run through the first block with its pre-conv residual."""
    block = model.layers[0]
    conv = attention = None
    features = []
    for part in ids.split(chunk, 1):
        h = model.emb(part)
        z, conv = block.causal_conv.step(h, conv)
        z, attention = block.attention.step(block.attention_norm(z), attention)
        h = h + z
        h = h + block.ffn(block.ffn_norm(h))
        features.append(model.pre(h))
    return torch.cat(features, 1)


def _writes(model, base, strength, center):
    # The checkpoint gives exactly unit advance on every digit. Thus fallback
    # leaves amount at one, regardless of content confidence.
    position = center.unsqueeze(-1).unsqueeze(-1).float()
    scores = model.address(base, position, torch.ones_like(position))
    top, indices = scores.topk(model.config.topk, -1)
    weights = torch.zeros_like(scores).scatter(-1, indices, top.softmax(-1))
    writes = weights * strength.unsqueeze(-1)
    slot = center.unsqueeze(-1).expand_as(strength)
    amount = writes.gather(-1, slot.unsqueeze(-1)).squeeze(-1)
    return torch.stack((amount, writes.sum(-1), (writes.argmax(-1) == slot).float()), -1)


def _stats(values, mask):
    n = int(mask.sum())
    stats = dict(digits=n)
    if n:
        for name, v in zip(("center_write", "gate_mass", "center_top1"),
                           values[mask].double().mean(0).unbind(-1), strict=True):
            stats[name] = v.tolist()
    return stats


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = factory.load(root, "selective", "h2", 0, "sync").float().eval()
    features = model.pre(model.emb.weight)
    assert model.velocities(features).tolist() == [[0., 0.]] + [[1., 0.]]*8 + [[0., 1.]]
    assert model.transition.tolist() == [[0., 0.], [1., 0.]] and model.config.slots == 32
    folder = root/"eval"/"selective-h2-0"
    record = json.loads((folder/"intervene.json").read_text())
    assert digest(factory.path(root, "selective", "h2", 0, "sync")) == record["weights_sha256"]
    assert digest(folder/"intervene.pt") == record["answers_sha256"]
    answers = torch.load(folder/"intervene.pt", weights_only=True, map_location="cpu")
    x, y, pos, chunk = copy_eval._examples("many", copy_eval.CASES["many"])
    times = ((x > 0) & (x < 9)).nonzero()[:, 1].view_as(y)
    assert torch.equal(x.gather(1, times), y)
    center = (torch.arange(y.size(1)) + 1).remainder(32).expand_as(y)
    offsets = times % 63
    outputs = {"unchanged": [], "both": []}
    original, mix = model.config, model.phase_mix.clone()
    for start in range(0, len(x), 8):
        sl = slice(start, start + 8)
        h = _features(model, x[sl], chunk)
        q = model.query(h).unflatten(-1, (model.heads, model.key_width))
        lag = torch.cat((torch.zeros_like(q[:, :1]), q[:, :-1]), 1)
        rows = torch.arange(len(h))[:, None]
        base = model._content(lag[rows, times[sl]])
        strength = model.gate(h[rows, times[sl]]).sigmoid()
        for setting in outputs:
            model.config = original
            model.phase_mix.copy_(mix)
            intervene.change(model, setting)
            outputs[setting].append(_writes(model, base, strength, center[sl]))
    result = dict(mode="h2", seed=0, task="many", chunk=chunk, precision="cpu-fp32",
                  weights_sha256=record["weights_sha256"], answers_sha256=record["answers_sha256"],
                  input_sha256=copy_eval.sha(x), target_sha256=copy_eval.sha(y), results={})
    # Record both evaluations of the unmodified weights. GPU answers can
    # differ on a near tie; never mix the two sets of correctness masks.
    main = json.loads((folder/"result.json").read_text())
    assert main["weights_sha256"] == record["weights_sha256"]
    assert main["answers_sha256"] == digest(folder/"answers.pt")
    result["main_answers_sha256"] = main["answers_sha256"]
    outputs["main"] = outputs["unchanged"]
    for setting, parts in outputs.items():
        values = torch.cat(parts)
        if setting == "main":
            pred = torch.load(folder/"answers.pt", weights_only=True, map_location="cpu")["many"]
            ref = main["copy"]["many"]
        else:
            pred = answers["many-"+setting]
            ref = record["results"]["many"][setting]
        assert copy_eval.sha(pred) == ref["prediction_sha256"] and ref["input_sha256"] == copy_eval.sha(x)
        errors = intervene.errors(x, y, pred, 43)
        if setting != "main":
            assert errors == ref["errors"]
        row = dict(errors=errors, wrong=int((pred != y).sum()), groups={})
        for key, subset in (("all", offsets >= 0), ("0", offsets == 0),
                            ("1", offsets == 1), ("2+", offsets >= 2)):
            row["groups"][key] = {label: _stats(values, subset & mask)
                                  for label, mask in (("all", offsets >= 0), ("wrong", pred != y),
                                                      ("correct", pred == y))}
        result["results"][setting] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    args = parser.parse_args()
    out = run(args.root)
    (args.root/"overwrite.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for label, row in out["results"].items():
        print(label, row["wrong"], row["groups"]["0"], row["groups"]["2+"]["all"])
