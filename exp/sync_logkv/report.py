"""Recount all saved answers and export per-seed results without running inference."""
import argparse
import csv
import json
from pathlib import Path

from .audit import ARMS, STRESSED, audit
from .confirm import MODES, check
from .train import ROOT


def rows(root):
    for seed in range(4):
        for variant, modes in ARMS.items():
            for mode in modes:
                suites = ["eval"]
                if mode in STRESSED:
                    suites.append("stress")
                if variant == "margin" and mode in MODES:
                    suites.append("confirm")
                for suite in suites:
                    name = f"{mode}-{seed}" if suite == "confirm" else f"{variant}-{mode}-{seed}"
                    record = json.loads((root/suite/name/"summary.json").read_text())
                    for key, row in record["rows"].items():
                        turns = row["exact"] if suite == "eval" else row["by_turn"]
                        count = row["n"]
                        yield dict(variant=variant, mode=mode, seed=seed, suite=suite, case=key,
                                   streams=count, all_exact=row["all_exact"],
                                   first=turns[0], second=turns[1] if len(turns)>1 else "",
                                   last=turns[-1], requests=count*len(turns),
                                   request_exact=sum(turns),
                                   digits=row.get("total_digits", row.get("digits")),
                                   correct=sum(row["correct"]) if suite == "eval" else row["correct"],
                                   weights=record["weights_sha256"])


def export(root, dest):
    report = audit(root)
    confirm = check(root)
    data = list(rows(root))
    report["confirmation_cells"] = sum(r["suite"] == "confirm" for r in data)
    dest.mkdir(parents=True, exist_ok=True)
    for name, obj in (("audit", report), ("confirmation", confirm)):
        (dest/f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    with (dest/"summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print(len(data), "audited rows", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--dest", type=Path, required=True)
    export(**vars(p.parse_args()))
