"""Plot the ordered-memory ablation from the CPU audit and the archived controls."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ARCHIVE = Path(__file__).resolve().parents[2] / "doc/experiments/trace-logkv-20261216"
BOUNDS = (0, 2048, 4096, 8192, 16384, 32768, 65536)
TRAIN_MAX = 2028
INK, MUTED = "#162C43", "#516579"
# Keys are run prefixes. A single-task prefix is expanded for each panel.
STYLE = {
    "joint": ("Full · 3 tasks", "#007763", "o", "-"),
    "assoc-joint": ("No order · 3 tasks", "#BD480F", "s", "-"),
    "assoc-joint4": ("No order · 4 tasks", "#7952B3", "^", "--"),
    "assoc": ("No order · single", "#2067B2", "D", ":"),
    "full": ("Full · single", "#3D5264", "v", "-"),
}
COPY_DIALOGUE = ("joint", "assoc-joint", "assoc-joint4", "assoc")
PCFG = ("full", "assoc", "assoc-joint4")


def names(group, task):
    prefix = f"{group}-{task}" if group in ("assoc", "full") else group
    seeds = [0] if group == "assoc" and task != "pcfg" else range(3)
    return [f"{prefix}-{seed}" for seed in seeds]


def load_data(report):
    runs, records = {}, {}
    for folder, historical in ((ARCHIVE, True), (report, False)):
        data = json.loads((folder / "audit.json").read_text())["runs"]
        if historical:
            data = {k: v for k, v in data.items() if k.startswith("joint-")}
        runs.update(data)
        with (folder / "copy.csv").open() as src:
            for row in csv.DictReader(src):
                task, run = row["task"], row["run"]
                if task not in ("copying", "selective-copying") or run not in data:
                    continue
                key = (run, task, int(row["T"]))
                if key in records or int(row["n"]) != 256:
                    raise ValueError(f"Invalid copy sample coverage for {key}")
                records[key] = tuple(int(row[k]) for k in ("token_correct", "string_correct", "n"))
    return runs, records


def percent(good, total):
    if not total:
        return "—"
    if good == total or not good:
        return "100%" if good else "0%"
    pct = f"{100 * good / total:.2f}%"
    return {"100.00%": ">99.99%", "0.00%": "<0.01%"}.get(pct, pct)


def copy_panel(fig, left, title, task, records):
    ax = fig.add_axes((left + .03, .564, .409, .223))
    ax.set_xscale("log", base=2)
    ax.set_xlim(.91, 146000)
    ax.set_ylim(-2, 104)
    ax.set_xticks([1, 8, 64, 512, 4096, 32768, 131072],
                  ["1", "8", "64", "512", "4,096", "32,768", "131,072"])
    ax.set_yticks(range(0, 101, 25), [f"{i}%" for i in range(0, 101, 25)])
    ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#DCE4EA", linewidth=.8)
    ax.axvspan(TRAIN_MAX, 146000, color="#EFF4FA", zorder=0)
    ax.axvline(TRAIN_MAX, color="#8497A6", lw=1, ls="--")
    ax.text(TRAIN_MAX * 1.21, 89, "EXTRAPOLATION   T > 2,028", fontsize=8,
            color=MUTED, weight="bold")
    fig.text(left, .811, title, fontsize=15, weight="bold", color=INK)
    fig.text(left + .233, .514, "Horizon T  ·  logarithmic scale", ha="center", color=MUTED)
    fig.text(left, .479, "Exact 10-digit matches beyond training  ·  13 horizons",
             color=INK, weight="bold", size=11)
    horizons = sorted(t for r, k, t in records if (r, k) == ("joint-0", task))
    if len(horizons) != 41 or horizons[-13:] != [2048, 3072, 4096, 6144, 8192, 12288, 16384,
                                                24576, 32768, 49152, 65536, 98304, 131072]:
        raise ValueError("Unexpected archived evaluation grid")
    for i, group in enumerate(COPY_DIALOGUE):
        label, color, marker, style = STYLE[group]
        digits, correct, examples = [], 0, 0
        for horizon in horizons:
            counts = [records[run, task, horizon] for run in names(group, task)]
            tok, exact, n = map(sum, zip(*counts))
            digits.append(100 * tok / (10 * n))
            if horizon > TRAIN_MAX:
                correct += exact
                examples += n
        # Offset only the marker schedule. Identical data stay at identical coordinates.
        ax.plot(horizons, digits, color=color, lw=1.8, ls=style, marker=marker, ms=5,
                markeredgewidth=.6, markeredgecolor="white", markevery=(i, 5))
        x = left + .111 * i
        fig.text(x, .448, label, color=color, size=9.4, weight="bold")
        fig.text(x, .420, f"{correct:,} / {examples:,}", color=INK, size=13.5, weight="bold")


def window_panel(fig, left, title, subtitle, task, runs):
    """Print counts alongside rates so ties and tiny GET differences remain visible."""
    grammar = task == "pcfg"
    groups = PCFG if grammar else COPY_DIALOGUE
    num, den = ("valid_sentence_count", "sentence_count") if grammar else ("correct", "questions")
    fig.text(left, .358, title, fontsize=15, weight="bold", color=INK)
    fig.text(left, .331, subtitle, color=MUTED)
    ax = fig.add_axes((left, .113, .445, .183))
    ax.set(xlim=(-1.82, 6), ylim=(len(groups), -.45))
    ax.set_axis_off()
    shades = LinearSegmentedColormap.from_list("accuracy", ["#F0F4F9", "#ACD4E0", "#0B4C68"])
    for j, (a, b) in enumerate(zip(BOUNDS, BOUNDS[1:])):
        ax.text(j + .5, -.22, f"{a//1024}–{b//1024}k", color=MUTED, size=9.5,
                ha="center", va="center")
        for i, group in enumerate(groups):
            windows = []
            for run in names(group, task):
                data = runs[run][task]
                windows.append((data["free"] if grammar else data)["windows"][f"{a}-{b}"])
            good, total = (sum(w[k] for w in windows) for k in (num, den))
            value = good / total if total else 0
            if j == 0:
                label, color, *_ = STYLE[group]
                ax.text(-1.82, i + .5, label, color=color, size=9.5, va="center", weight="bold")
            ax.add_patch(Rectangle((j, i), 1, 1, fc=shades(value) if total else "#ECEFF2",
                                   ec="white", lw=2))
            fg = "white" if value > .75 else INK
            ax.text(j + .5, i + .35, percent(good, total), va="center", ha="center",
                    size=10.4, weight="bold", color=fg)
            ax.text(j + .5, i + .72, f"{good}/{total}" if total else "none", ha="center",
                    va="center", size=7.7, color=fg)
        if grammar:
            coverage = sum(runs[r]["pcfg"]["completion"]["streams_with_end"][f"{a}-{b}"]
                           for r in names("assoc-joint4", task))
            ax.text(j + .5, 3.28, f"{coverage}/12", ha="center", size=8.7, color=INK,
                    clip_on=False)
    if grammar:
        ax.text(-1.82, 3.28, "4 tasks · streams with END", fontsize=8.6,
                color=STYLE["assoc-joint4"][1], clip_on=False)


def plot(report):
    runs, records = load_data(report)
    fig = plt.figure(figsize=(16, 10.8), facecolor="white")
    fig.text(.042, .942, "TraceLogKV  /  Training with and without ordered memory",
             color=INK, size=22, weight="bold")
    fig.text(.042, .906, "Three tasks combine both copying tasks and SET/GET.  "
             "Four tasks add PCFG.  Single-task runs train on the displayed task alone.",
             size=11.5, color=MUTED)
    handles = [Line2D([], [], color=c, marker=m, ls=ls, lw=2, label=label)
               for label, c, m, ls in STYLE.values()]
    fig.legend(handles=handles, ncol=5, loc="center", bbox_to_anchor=(.5, .866),
               frameon=False, fontsize=11, labelcolor=INK, columnspacing=3.4)
    copy_panel(fig, .042, "A    Copying  ·  digit accuracy", "copying", records)
    copy_panel(fig, .52, "B    Selective Copying  ·  digit accuracy", "selective-copying", records)
    window_panel(fig, .042, "C    SET/GET  ·  exact answer",
                 "Correct value and EOT per GET question, with greedy feedback",
                 "dialogue", runs)
    window_panel(fig, .52, "D    PCFG  ·  valid sentences",
                 "Valid per completed sentence, grouped by END in free generation",
                 "pcfg", runs)
    fig.text(.042, .065, "Counts pool three training seeds per group, except single-task copying "
             "and SET/GET (seed 0).  All copying runs share the same 256 examples at each horizon.",
             size=10.3, color=MUTED)
    fig.text(.042, .038, "The lower panels show correct / total in each history window "
             "(1k = 1,024 tokens), pooling four streams per seed.  Darker cells indicate higher rates.",
             size=10.3, color=MUTED)
    fig.savefig(report / "order.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    plot(parser.parse_args().report)
