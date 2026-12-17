"""Generate compact aggregates and the read/write map from audited results."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def group(items):
    groups = defaultdict(list)
    for run in items.values():
        meta = run["meta"]
        kind = meta["variant"] + ("-ramp" if meta.get("schedule") == "ramp" else "")
        groups[meta["task"] + "-" + kind].append(run)
    return groups


def combine(rows):
    return dict(n=sum(r["n"] for r in rows), digits=sum(r["digits"] for r in rows),
                exact=sum(r["exact"] for r in rows))


def aggregate(runs):
    seeds = [r["meta"]["seed"] for r in runs]
    assert len(seeds) == len(set(seeds))
    result = dict(seeds=seeds, train=mean(r["last"]["accuracy"] for r in runs))
    if "pcfg" in runs[0]:
        for window in ("0-2048", "32768-65536"):
            free = [r["pcfg"]["free"]["windows"][window] for r in runs]
            gold = [r["pcfg"]["gold"]["windows"][window] for r in runs]
            result[window] = dict(n=sum(r["sentence_count"] for r in free),
                                  valid=sum(r["valid_sentence_count"] for r in free),
                                  legal_fraction=mean(r["model_legal_fraction"] for r in free),
                                  gold_nll=mean(r["nll"] for r in gold),
                                  gold_illegal=mean(r["illegal_probability"] for r in gold))
        return result
    if "dialogue" in runs[0]:
        late = [r["association"]["late"] for r in runs]
        result["association"] = dict(
            distinct=mean(row["distinct_sum"]/row["n"] for row in late),
            **{g: {k: sum(row["groups"][g][k] for row in late)
                   for k in ("n", "correct", "match")} for g in ("shared", "unique", "missing")})
        for name in ("in_domain", "late", "held"):
            pairs = []
            for run in runs:
                data = run["dialogue"]
                if name == "in_domain":
                    pairs.append((data["get_correct"], data["get_count"]))
                else:
                    row = data["stress"] if name == "held" else data["windows"]["32768-65536"]
                    pairs.append((row["correct"], row["questions"]))
            result[name] = dict(mean=mean(a/b for a, b in pairs), correct=sum(a for a, _ in pairs),
                                n=sum(b for _, b in pairs))
        return result
    for key in ("copy_eval", "full"):
        selected = [r for r in runs if key in r]
        if not selected:
            continue
        rows = defaultdict(list)
        for r in selected:
            for row in r[key]["rows"]:
                rows[row["T"]].append(row)
        assert all(len(v) == len(selected) for v in rows.values())
        scores = {t: combine(v) for t, v in sorted(rows.items())}
        summary = dict(seeds=[r["meta"]["seed"] for r in selected], scores=scores,
                       within=combine([r for t, r in scores.items() if t <= 2028]),
                       beyond=combine([r for t, r in scores.items() if t > 2028]))
        for metric in ("mean_distinct_reads", "mean_distinct_writes", "gate_zero", "gate_digits",
                       "top1_match", "top1_in_support", "diag_mass", "digit_mass"):
            summary[metric] = mean(r[key]["address"][metric] for r in selected)
        result[key] = summary
    if "confirm" in runs[0]:
        result["confirm"] = []
        for group_rows in zip(*(r["confirm"]["rows"] for r in runs), strict=True):
            first = group_rows[0]
            assert all((row["T"], row["M"]) == (first["T"], first["M"]) for row in group_rows)
            result["confirm"].append(dict(T=first["T"], M=first["M"], n=sum(r["n"] for r in group_rows),
                **{variant: {key: sum(r[variant][key] for r in group_rows)
                            for key in ("exact", "digits")} for variant in ("contextual", "margin")}))
    for key in ("variable", "probe"):
        selected = [r for r in runs if key in r]
        if not selected:
            continue
        sets = defaultdict(list)
        for run in selected:
            for row in run[key]["rows"]:
                name = (row["task"], row["T"], row.get("M", 10), row.get("P", 0),
                        row.get("condition", "normal"))
                sets[name].append(row)
        result[key] = dict(seeds=[r["meta"]["seed"] for r in selected],
                           rows=[dict(task=t, T=h, M=m, P=p, condition=c, **combine(rows))
                                 for (t, h, m, p, c), rows in sets.items()])
    return result


def plot(groups, out, variant="contextual"):
    ink = "#19354a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    fig = plt.figure(figsize=(12, 5.65), facecolor="white")
    fig.text(.047, .925, "Which input digits reach each answer?", fontsize=20, weight="bold")
    fig.text(.047, .865, "Selective Copying     /     T = 8,192     /     256 sequences per seed     /     seeds 0–3",
             fontsize=11, color="#526d80")
    cmap = LinearSegmentedColormap.from_list("weights", ["#f3f6f9", "#83cccb", "#006963", "#16394c"])
    for k, name in enumerate(("mild", variant)):
        runs = groups["selective-" + name]
        assert sorted(r["meta"]["seed"] for r in runs) == list(range(4))
        addresses = [r["copy_eval"]["address"] for r in runs]
        a = np.mean([s["matrix"] for s in addresses], axis=0)
        fractions = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-30)
        ax = fig.add_axes([.065 + k * .327, .215, .256, .545])
        img = ax.imshow(fractions * 100, vmin=0, vmax=80, cmap=cmap)
        ax.set_title("mild" if k == 0 else f"PhaseLogKV · {variant}", fontsize=13,
                     weight="bold", loc="left", pad=10, color=ink)
        ax.set_xlabel("Input digit", labelpad=4)
        if k == 0:
            ax.set_ylabel("Answer position", labelpad=6)
        ticks = np.arange(10)
        ax.set_xticks(ticks, ticks + 1)
        ax.set_yticks(ticks, ticks + 1)
        ax.set_xticks(ticks[:-1]+.5, minor=True)
        ax.set_yticks(ticks[:-1]+.5, minor=True)
        ax.tick_params(which="both", length=0, labelsize=9)
        ax.grid(which="minor", color="white", linewidth=1)
        for s in ax.spines.values():
            s.set_visible(False)
        x = .765 + k * .11
        fig.text(x, .71, name, fontsize=11, weight="bold")
        for i, (metric, label) in enumerate([("top1_match", "Dominant slot matched"),
                                            ("diag_mass", "Mean diagonal coefficient"),
                                            ("mean_distinct_reads", "Distinct read slots")]):
            y = .62 - i*.185
            if k == 0:
                fig.text(x, y, label, fontsize=10, color="#526d80")
            value = mean(s[metric] for s in addresses)
            text = (f"{value:.1%}" if i == 0 else f"{value:.5f}" if i == 1 else f"{value:.2f}")
            fig.text(x, y-.064, text, weight="bold", fontsize=13, color=ink if not k else "#006963")
    bar = fig.colorbar(img, cax=fig.add_axes([.677, .215, .014, .545]), extend="max")
    bar.set_ticks([0, 20, 40, 60, 80], labels=["0%", "20%", "40%", "60%", "80%"])
    bar.ax.tick_params(labelsize=9)
    bar.outline.set_visible(False)
    fig.text(.047, .048, "Color shows each input’s share of the direct digit contribution to one answer. "
             "Coefficients are averaged before row normalization.", fontsize=9, color="#526d80")
    fig.savefig(out / "addresses.png", dpi=155)
    plt.close(fig)


def main(out):
    groups = group(json.loads((out / "audit.json").read_text()))
    result = {k: aggregate(runs) for k, runs in groups.items()}
    (out / "aggregate.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    plot(groups, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(**vars(parser.parse_args()))
