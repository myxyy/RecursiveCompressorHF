"""Show held-key recall, late GET answers and slot collisions by training seed."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


MAIN = ("base", "mi", "cut", "orth", "mi-cut", "mi-orth", "cut-orth", "all",
        "floor", "floor-all", "post", "mild", "mild-post")
ADDITIONAL = ("base", "mi", "mi-cut", "mild", "mild-post")
INK, MUTED = "#132C42", "#466076"
COLUMNS = (
    ("distinct", "Distinct slots", "#255786", "#A8CFEB"),
    ("collision", "Keys sharing a slot  (%)", "#9D3D15", "#F5BE8E"),
    ("late", "Late GET  (%)", "#006055", "#8AD8C8"),
    ("held", "Held keys  (%)", "#006055", "#8AD8C8"),
)
SCALES = {key: LinearSegmentedColormap.from_list(key, ["#F3F6F9", tint, shade])
          for key, _, shade, tint in COLUMNS}


def data(path):
    rows = {}
    with path.open(newline="") as src:
        for row in csv.DictReader(src):
            ident = row["variant"], int(row["seed"])
            if ident in rows:
                raise ValueError(f"Duplicate variant and seed: {ident}")
            rows[ident] = {key: float(row[key]) for key, *_ in COLUMNS}
            for key, val in rows[ident].items():
                lower, upper = (1, 16) if key == "distinct" else (0, 1)
                if not lower <= val <= upper:
                    raise ValueError(f"Invalid {key} for {ident}")
    return rows


def number(key, value, places):
    if key == "distinct":
        return f"{value:.{places}f}"
    if value == 1:
        return "100"
    if value == 0:
        return "0"
    text = f"{100 * value:.{places}f}"
    if float(text) == 100:
        return ">" + f"{100 - 10**(-places):.{places}f}"
    if float(text) == 0:
        return "<" + f"{10**(-places):.{places}f}"
    return text


def plot(report):
    rows = data(report / "summary.csv")
    fig = plt.figure(figsize=(16.6, 12.7), facecolor="white")
    ax = fig.add_axes((.031, .025, .938, .95))
    ax.set_axis_off()
    ax.set_xlim(-2.03, 21.64)
    ax.set_ylim(30.6, 0)

    def label(x, y, text, color=INK, size=10, bold=False, align="left"):
        ax.text(x, y, text, ha=align, va="center", color=color, fontsize=size,
                weight="bold" if bold else "normal")

    def section(y, letter, variants, seeds):
        label(-2.03, y, letter, INK, 12.4, True)
        label(-2.03, y + .78, "VARIANT", MUTED, 9.2, True)
        for g, (key, title, color, _) in enumerate(COLUMNS):
            x = 5.47 * g
            label(x + 2.60, y, title, color, 11.9, True, "center")
            for j, seed in enumerate(seeds):
                label(x + j + .5, y + .78, f"S{seed}", MUTED, 9, False, "center")
            label(x + 4.61, y + .78, "Mean", color, 9.4, True, "center")

        y += 1.2
        begin = y
        for i, name in enumerate(variants):
            if i in (8, 10, 11):
                y += .17
            label(-2.03, y + .48, name, INK, 10.9, True)
            for g, (key, _, color, _) in enumerate(COLUMNS):
                values = [rows[name, seed][key] for seed in seeds]
                for j, value in enumerate([*values, mean(values)]):
                    avg = j == len(seeds)
                    x = g * 5.47 + j
                    width = 1.22 if avg else 1
                    scaled = (value - 1) / 15 if key == "distinct" else value
                    fill = SCALES[key](float(scaled))
                    ax.add_patch(Rectangle((x, y), width, .96, fc=fill, ec="white", lw=1.5))
                    label(x + width/2, y + .48, number(key, value, 2 if avg else 1),
                          "white" if scaled >= .735 else INK,
                          10.35 if avg else 9.9, avg, "center")
            y += .96
        for g, (_, _, color, _) in enumerate(COLUMNS):
            x = g * 5.47 + 4
            ax.add_patch(Rectangle((x, begin), 1.22, y - begin,
                                   fc="none", ec=color, lw=1.15))

    label(-2.03, .57, "SoftLogKV   /   Slot collisions and SET/GET accuracy by training seed", INK, 20, True)
    label(-2.03, 1.59, "Each S column shows one seed. The outlined mean gives each seed equal weight. "
          "Darker cells mark higher values within each column group.", MUTED, 11.15)
    section(2.93, "A   Seeds 0–3", MAIN, range(4))
    section(18.30, "B   Seeds 4–7", ADDITIONAL, range(4, 8))
    ax.hlines(25.05, -2.03, 21.64, color="#CBD7DE", lw=1)
    label(-2.03, 25.71, "Routing", "#255786", 10.4, True)
    label(0, 25.71, "At each GET, count distinct dominant slots for the latest SET of each of 16 keys "
          "and the share of keys with a common dominant slot. Average across GETs.", MUTED, 10.2)
    label(-2.03, 26.56, "Accuracy", "#006055", 10.4, True)
    label(0, 26.56, "Late GET covers positions 32,768–65,536. The separate held-key test asks about keys "
          "after 5,500 turns without access. Exact replies require the value and end-of-turn token.", MUTED, 10.2)
    label(-2.03, 27.61, "Variants", INK, 10.4, True)
    label(0, 27.61, "base uses tied4.  mi adds mutual information regularization.  cut subtracts 0.1 from "
          "top-4 probabilities, clips at zero and renormalizes.  orth initializes slot keys orthogonally.", MUTED, 10.2)
    label(0, 28.45, "all combines mi, cut and orth.  floor caps the marginal entropy reward at ln(8).  "
          "floor-all combines floor, cut and orth.  post applies cut to the base model only at inference.", MUTED, 10.2)
    label(0, 29.29, "mild uses one quarter of the conditional entropy weight in mi, "
          "with the same marginal entropy reward.  mild-post applies cut to mild only at inference.", MUTED, 10.2)
    fig.savefig(report / "balance.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    plot(parser.parse_args().report)
