"""CPU recount of stacked copy errors by request and nominal 32-digit period."""
import argparse
import json
from pathlib import Path

import torch

from exp.multihead_assoc import copy_eval
from exp.sync_logkv.train import digest
from . import factory


def _counts(wrong, matches, index):
    early = index < 32
    return dict(first32_digits=wrong.size(0)*int(early.sum()), first32_wrong=int(wrong[:, early].sum()),
                later_digits=wrong.size(0)*int((~early).sum()), later_wrong=int(wrong[:, ~early].sum()),
                wrong_matching_lag32=int(matches.sum()))


def analyze(case, x, target, answer, *, detailed=False):
    """Index actual input digits, retaining digits whose answers were canceled."""
    batch = len(x)
    payload = x[(0 < x) & (x < 9)].view(batch, -1)
    lengths = [n for n, _, _ in case.turns]
    index = torch.cat([t*case.length + torch.arange(n) for t, n in enumerate(lengths)])
    if not torch.equal(payload[:, index], target):
        raise ValueError("Input digits and requested targets disagree")
    wrong = answer != target
    matches = wrong & (index >= 32) & answer.eq(payload[:, (index-32).clamp_min(0)])
    misses = torch.stack([g.any(1) for g in wrong.split(lengths, dim=1)], 1)
    result = dict(series=batch, series_exact=int((~misses.any(1)).sum()),
                  requests=misses.numel(), request_exact=int((~misses).sum()),
                  **_counts(wrong, matches, index))
    if not detailed:
        return result

    if lengths != [10]*128 or len(index) != 40*32:
        raise ValueError("The detailed probe expects 128 full requests of ten digits each")
    first = wrong.long().argmax(1)[wrong.any(1)]
    result.update(
        earliest_wrong_digit=int(first.min()) + 1 if len(first) else None,
        first_wrong_count_by_turn=(first//10).bincount(minlength=128).tolist(),
        first_wrong_count_by_period=(first//32).bincount(minlength=40).tolist(),
        requests_exact_by_turn=(~misses).sum(0).tolist(),
        wrong_by_turn=wrong.view(batch, 128, 10).sum((0, 2)).tolist(),
        wrong_by_digit=wrong.view(batch, 128, 10).sum((0, 1)).tolist(),
        wrong_by_period=wrong.view(batch, 40, 32).sum((0, 2)).tolist(),
        wrong_matching_lag32_by_period=matches.view(batch, 40, 32).sum((0, 2)).tolist(),
        fourth_request=_counts(wrong[:, 30:40], matches[:, 30:40], index[30:40]),
        # Neighboring offsets use exactly the same eligible errors as lag 32 here.
        lag_control=dict(eligible_wrong=int(wrong[:, 33:].sum()), matches={
            str(lag):int((wrong[:, 33:] & answer[:, 33:].eq(payload[:, index[33:]-lag])).sum())
            for lag in (31, 32, 33)}))
    return result


def load(root, mode, seed):
    run = root/"eval"/f"selective-{mode}-{seed}"
    record = json.loads((run/"base.json").read_text())
    path = run/"answers.pt"
    if (record["mode"], record["seed"], record["stage"], record["task"]) != (
            mode, seed, "sync", "selective") or digest(path) != record["answers_sha256"]:
        raise ValueError(f"Unexpected saved evaluation at {path}")
    answers = torch.load(path, weights_only=True, map_location="cpu")
    return record, answers


def export(root, dest, modes=None, seeds=(0, 1)):
    torch.set_num_threads(1)
    if not modes:
        modes = [mode for mode in factory.MODES if all(
            (root/"eval"/f"selective-{mode}-{seed}"/"base.json").exists() for seed in seeds)]
    if not modes or len(set(seeds)) != len(seeds):
        raise ValueError("Expected completed evaluations and distinct seeds")
    report = dict(seeds=list(seeds), period_digits=32, turns=128, digits_per_turn=10,
                  first_digit_index=1, modes={})
    for mode in modes:
        runs = [load(root, mode, s) for s in seeds]
        rows = [dict(seed=s, weights_sha256=r["weights_sha256"], answers_sha256=r["answers_sha256"],
                     cases={}) for s, (r, _) in zip(seeds, runs, strict=True)]
        pooled = {}
        for name, case in copy_eval.CASES.items():
            x, y, pos, chunk = copy_eval._examples(name, case)
            for row, (meta, preds) in zip(rows, runs, strict=True):
                if copy_eval._score(case, x, y, pos, chunk, preds[name]) != meta["copy"][name]:
                    raise ValueError(f"Invalid {name} predictions for {mode} seed {row['seed']}")
                row["cases"][name] = analyze(case, x, y, preds[name], detailed=name == "many")
            pred = torch.cat([p[name] for _, p in runs])
            pooled[name] = analyze(case, x.repeat(len(runs), 1), y.repeat(len(runs), 1),
                                   pred, detailed=name == "many")
        report["modes"][mode] = dict(rows=rows, pooled=pooled)
        many = pooled["many"]
        print(mode, {k:v for k,v in many.items() if isinstance(v, int)}, flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/"copy_analysis.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=factory.ROOT)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=factory.MODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=(0, 1))
    export(**vars(parser.parse_args()))
