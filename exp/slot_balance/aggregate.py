"""Compute the per-cohort summaries and paired main effects shown in the report."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .audit import PRIMARY, SECONDARY, TRANSFER, read, save

FIELDS = ("distinct", "collision", "read_match", "active", "write", "in_domain", "late", "held")
FACTORS = {
    "mi": [("base", "mi"), ("cut", "mi-cut"), ("orth", "mi-orth"), ("cut-orth", "all")],
    "cut": [("base", "cut"), ("mi", "mi-cut"), ("orth", "cut-orth"), ("mi-orth", "all")],
    "orth": [("base", "orth"), ("mi", "mi-orth"), ("cut", "cut-orth"), ("mi-cut", "all")],
}


def stats(rows):
    data = {key: mean(r[key] for r in rows) for key in FIELDS}
    for k in ("shared", "unique", "late", "held"):
        for field in ("correct", "n"):
            data[f"{k}_{field}"] = sum(int(r[f"{k}_{field}"]) for r in rows)
    data["late_90"] = sum(r["late"] >= .9 for r in rows)
    data["held_90"] = sum(r["held"] >= .9 for r in rows)
    data["both_90"] = sum(r["held"] >= .9 and r["late"] >= .9 for r in rows)
    return data


def aggregate(directory):
    with (directory/"summary.csv").open() as src:
        rows = {(r["variant"], int(r["seed"])): {k: float(v) for k, v in r.items() if k != "variant"}
                for r in csv.DictReader(src)}
    results = {}
    for name, seeds, variants in (("primary", range(4), PRIMARY), ("additional", range(4, 8), SECONDARY),
                                  ("combined", range(8), SECONDARY)):
        results[name] = {v: stats([rows[v, s] for s in seeds]) for v in (*variants, "mild", "mild-post")}

    def contrast(comparisons):
        return {k: mean(rows[b, s][k] - rows[a, s][k] for a, b in comparisons for s in range(4))
                for k in FIELDS}

    results["factor_effects"] = {k: contrast(v) for k, v in FACTORS.items()}
    runs = read(directory/"audit.json")["runs"]
    results["selective"] = {}
    for variant in TRANSFER:
        pair = [runs[f"selective-{variant}-{s}"]["result"] for s in range(2)]
        horizons = []
        for sample in zip(*(p["rows"] for p in pair), strict=True):
            a, b = sample
            assert a["T"] == b["T"] and a["n"] == b["n"] == 256
            horizons.append(dict(T=a["T"], digits=a["digits"]+b["digits"],
                                 exact=a["exact"]+b["exact"], n=a["n"]+b["n"]))
        results["selective"][variant] = dict(horizons=horizons, same_reads=sum(
            p["address"]["all_10_reads_same"] for p in pair))
    dialogues = [item for name, item in runs.items() if name.startswith("dialogue-")]
    feedback = [group for item in dialogues for group in item["result"]["feedback"].values()]
    replay = [item["diagnostics"]["replay_997"] for item in dialogues]
    results["checks"] = dict(
        runs=len(runs), dialogues=len(dialogues),
        generated=sum(row["response_tokens"] for row in feedback),
        changed=sum(row["changed"] for row in feedback),
        replayed_997=sum(row["response_tokens"] for row in replay),
        changed_997=sum(row["changed"] for row in replay),
        different_runs_997=sum(row["changed"] > 0 for row in replay),
        ties=sum(x["diagnostics"]["midstream"]["ties"] for x in dialogues),
        sets=sum(x["diagnostics"]["midstream"]["sets"] for x in dialogues),
        min_gap=min(x["result"]["stress"]["min_gap"] for x in dialogues),
        max_gap=max(x["result"]["stress"]["max_gap"] for x in dialogues))
    save(directory/"aggregate.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.directory), indent=2))
