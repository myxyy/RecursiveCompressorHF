"""Fresh paired probes after selecting visible, including two causal interventions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .audit import stress_gold
from .evaluate import predict, prepare
from .stress import Stress, recount
from .train import BASE, ROOT, digest


# Model, inputs and controls are fixed before running this suite.
MODES = ("base", "joint", "eventpause", "visible", "visible-off", "visible-blind")
CASES = {
    "pair": Stress(7912330, 256, 10, 149, [(10, 0, 0)]*2),
    "interrupt": Stress(7912331, 128, 10, 83, [
        (10, 2, 1), (6, 4, 23), (1, 0, 0), (10, 9, 64), (7, 1, 129), (10, 4, 37),
        (8, 0, 0), (10, 2, 511), (5, 3, 137), (10, 8, 79), (3, 1, 29), (10, 7, 1025)]),
    "wait": Stress(7912332, 32, 10, 251, [(10, 5, 4096)]*4),
    "turns": Stress(7912333, 64, 10, 39, [(10, 0, 0)]*128),
    "capacity": Stress(7912334, 128, 40, 283, [(40, 0, 0)]*2),
}
LONG = {
    "single": Stress(7912335, 16, 10, 131072, [(10, 0, 0)]),
    "stream": Stress(7912336, 16, 10, 32771, [(10, 0, 0)]*4),
}


def cases_for(mode):
    return {**CASES, **LONG} if mode in ("base", "visible") else CASES


def run(seed, root=ROOT, parents=BASE):
    for mode in MODES:
        model, path = prepare(root, parents, "margin", mode, seed)
        folder = root/"confirm"/f"{mode}-{seed}"
        folder.mkdir(parents=True, exist_ok=False)
        output, rows = {}, {}
        cases = cases_for(mode)
        model.cuda()
        for name, case in cases.items():
            x, y, index = case.examples()
            answer = predict(model, x, 2048, 16).index_select(1, index)
            output[name] = answer
            rows[name] = recount(case, answer, y)
            if name == "interrupt" and mode == "visible":
                # Repartition across pauses, including 1-token remainders.
                output["replay"] = predict(model, x, 127, 16).index_select(1, index)
        torch.save(output, folder/"answers.pt")
        record = dict(seed=seed, mode=mode, chunk=2048, batch=16, replay_chunk=127,
                      cases={k:asdict(v) for k,v in cases.items()}, rows=rows, path=str(path),
                      weights_sha256=digest(path), answers_sha256=digest(folder/"answers.pt"))
        (folder/"summary.json").write_text(json.dumps(record, indent=2))
        print(seed, mode, {k:r["all_exact"] for k,r in rows.items()}, flush=True)


def check(root=ROOT):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    result = {}
    gold = {name:stress_gold(case) for name,case in {**CASES, **LONG}.items()}
    changed = compared = 0
    for mode in MODES:
        cases = cases_for(mode)
        result[mode] = {}
        for seed in range(4):
            folder = root/"confirm"/f"{mode}-{seed}"
            meta = json.loads((folder/"summary.json").read_text())
            _, path = prepare(root, BASE, "margin", mode, seed)
            assert meta["mode"] == mode and meta["seed"] == seed
            assert meta["weights_sha256"] == digest(path) and meta["path"] == str(path)
            assert meta["answers_sha256"] == digest(folder/"answers.pt")
            assert meta["cases"] == json.loads(json.dumps({k:asdict(v) for k,v in cases.items()}))
            out = torch.load(folder/"answers.pt", weights_only=True, map_location="cpu")
            assert set(out) == set(cases) | ({"replay"} if mode == "visible" else set())
            if mode == "visible":
                changed += int((out["replay"] != out["interrupt"]).sum())
                compared += out["interrupt"].numel()
            for name, case in cases.items():
                target = torch.cat(gold[name], 1)
                assert out[name].shape == target.shape and out[name].max() < 10
                match = target == out[name]
                req = match.split([a for a,_,_ in case.turns], dim=1)
                exact = int(match.all(1).sum())
                assert meta["rows"][name] == dict(all_exact=exact, n=case.batch,
                    by_turn=[int(t.all(1).sum()) for t in req], correct=int(match.sum()), digits=target.numel())
                record = result[mode].setdefault(name, dict(by_seed=[], n=4*case.batch,
                    exact=0, correct=0, digits=0, request_count=0, request_exact=0))
                record["by_seed"].append(exact)
                record["exact"] += exact
                record["correct"] += int(match.sum())
                record["digits"] += target.numel()
                record["request_count"] += len(req)*case.batch
                record["request_exact"] += sum(int(t.all(1).sum()) for t in req)
    return dict(rows=result, alternate_chunk=dict(changed=changed, compared=compared))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.seed is None:
        print(json.dumps(check(args.root), indent=2))
    else:
        run(args.seed, args.root)
