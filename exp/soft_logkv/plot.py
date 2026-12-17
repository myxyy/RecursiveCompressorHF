"""Plot the SoftLogKV ablation from audited per-seed counts."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


MAIN = ("first", "token", "context", "top4", "dynamic", "both")
EXTRA = ("lag", "tied", "tied4", "tied4dyn")
DESCRIPTION = {
    "first": "Embedding  ·  before layer 1",
    "token": "Embedding  ·  before layer 2",
    "context": "Layer 1 output  ·  before layer 2",
    "top4": "Context + top-4 writes",
    "dynamic": "Context + dynamic read keys",
    "both": "Context + top-4 + dynamic keys",
    "lag": "Previous-token write address",
    "tied": "Lag + shared query projection",
    "tied4": "Tied + top-4 writes",
    "tied4dyn": "Tied + top-4 + dynamic keys",
}
HORIZONS = (1, 128, 1024, 2048, 8192, 131072)
BOUNDS = (0, 2048, 4096, 8192, 16384, 32768, 65536)
INK, MUTED, DARK, PURPLE = "#162D43", "#445E74", "#066269", "#614793"
SHADE = LinearSegmentedColormap.from_list("standard", ["#F2F7F9", "#9DDBD9", "#278A91", "#035163"])
SPECIAL = LinearSegmentedColormap.from_list("extra", ["#F2EFFA", "#C5B7E1", "#886FB5", "#493374"])


def measurements(runs, variant, task):
    pair = [runs[f"{task}-{variant}-{seed}"]["result"]
            for seed in range(4 if variant.startswith("tied4") else 2)]
    if task == "selective":
        if any(tuple(row["T"] for row in x["rows"]) != HORIZONS for x in pair):
            raise ValueError(f"Incomplete horizon grid for {variant}")
        for rows in zip(*(x["rows"] for x in pair), strict=True):
            yield sum(row["digits"] for row in rows), 10 * sum(row["n"] for row in rows)
        extrap = [row for x in pair for row in x["rows"] if row["T"] > 2028]
        yield sum(row["exact"] for row in extrap), sum(row["n"] for row in extrap)
    else:
        for a, b in zip(BOUNDS, BOUNDS[1:]):
            rows = [x["windows"][f"{a}-{b}"] for x in pair]
            yield sum(row["correct"] for row in rows), sum(row["questions"] for row in rows)
        yield sum(x["stress"]["correct"] for x in pair), sum(x["stress"]["questions"] for x in pair)


def percent(correct, total):
    if correct == total:
        return "100%"
    if not correct:
        return "0%"
    pct = f"{100 * correct / total:.2f}%"
    return {"100.00%": ">99.99%", "0.00%": "<0.01%"}.get(pct, pct)


def plot(report):
    runs = json.loads((report / "audit.json").read_text())["runs"]
    fig = plt.figure(figsize=(15.5, 11.5), facecolor="white")
    ax = fig.add_axes((.034, .025, .932, .95))
    ax.set_axis_off()
    ax.set_xlim(-3.14, 7.36)
    ax.set_ylim(27.1, 0)

    def label(x, y, txt, color=INK, size=10, bold=False, align="left"):
        ax.text(x, y, txt, va="center", ha=align, fontsize=size,
                weight="bold" if bold else "normal", color=color)

    def table(y, task, variants):
        copying = task == "selective"
        titles = ([f"{t:,}" for t in HORIZONS] if copying else
                  [f"{a//1024}–{b//1024}k" for a, b in zip(BOUNDS, BOUNDS[1:])])
        label(-3.14, y, "VARIANT", MUTED, 9, True)
        label(-2.39, y, "MEMORY CONFIGURATION", MUTED, 9, True)
        start = 3 if copying else 1
        for j, title in enumerate(titles):
            label(j + .5, y, title, DARK if j >= start else MUTED, 10, True, "center")
        label(6.75, y, "10-digit exact" if copying else "Held keys", PURPLE, 10, True, "center")
        y += .35
        for i, variant in enumerate(variants):
            pos = y + i
            label(-3.14, pos + .5, variant, DARK if variant in MAIN else PURPLE, 11, True)
            label(-2.39, pos + .5, DESCRIPTION[variant], INK, 10)
            for j, (good, total) in enumerate(measurements(runs, variant, task)):
                if not 0 <= good <= total or not total:
                    raise ValueError(f"Invalid counts for {task} {variant} column {j}")
                x, width = (6.14, 1.22) if j == 6 else (j, 1)
                color = (SPECIAL if j == 6 else SHADE)(good / total)
                ax.add_patch(Rectangle((x, pos), width, 1, fc=color, ec="white", lw=1.75))
                fg = "white" if good / total > .63 else INK
                label(x + width/2, pos + .33, percent(good, total), fg, 11, True, "center")
                label(x + width/2, pos + .73, f"{good:,}/{total:,}", fg, 8.5, False, "center")
        ax.vlines(start, y, y + len(variants), colors=DARK, linestyles=(0, (3, 3)), lw=1.1)

    label(-3.14, .52, "SoftLogKV   /   Where and how to read and write", INK, 21, True)
    label(-3.14, 1.28, "Separate training per task. Counts pool seeds 0 and 1, plus seeds 2 and 3 for tied4 and tied4dyn. "
          "Dashed lines mark training limits.", MUTED, 11)

    label(-3.14, 2.40, "A    Selective Copying", INK, 14, True)
    label(0, 2.42, "Digit accuracy by horizon T", DARK, 11, True)
    label(7.36, 2.42, "Exact matches across the three horizons beyond training", PURPLE, 10, True, "right")
    table(3.2, "selective", MAIN)

    label(-3.14, 10.6, "B    SET/GET", INK, 14, True)
    label(0, 10.62, "Exact GET answers by history window", DARK, 11, True)
    label(7.36, 10.62, "Separate test after 5,500 turns without the key", PURPLE, 10, True, "right")
    table(11.4, "dialogue", MAIN)

    label(-3.14, 18.66, "C    SET/GET   ·   Additional trials", INK, 14, True)
    label(0, 18.68, "Write addresses use the previous token’s layer 1 output. Values and gates use the current token.",
          MUTED, 10.5)
    table(19.44, "dialogue", EXTRA)

    label(-3.14, 24.74, "A    Each seed uses the same 256 examples per horizon. "
          "The first six columns count individual digits. The final column counts whole 10-digit sequences.", MUTED, 10.4)
    label(-3.14, 25.54, "B, C    Exact answers include the value and end-of-turn token. "
          "History windows cover four streams per seed with greedy feedback. 1k = 1,024 tokens.", MUTED, 10.4)
    label(-3.14, 26.34, "The held-key test asks about eight keys in each of 16 separate streams per seed. "
          "All variants use 32 slots. Writes are dense unless marked top-4.", MUTED, 10.4)
    fig.savefig(report / "soft.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    plot(parser.parse_args().report)
