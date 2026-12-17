"""Plot all individual seeds and both inference policies from verified reports."""
import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from exp.multihead_assoc.audit import read, LATE
from .factory import MODES


def plot(dest):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "font.size":10})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.7), sharex=True)
    fig.subplots_adjust(left=.09, right=.965, bottom=.16, top=.875, wspace=.22, hspace=.38)
    blue, orange, grey = "#006e84", "#c45515", "#8a98ad"
    specs = [
        ("pcfg", "PCFG   長距離の閉じ記号の正答率（間に32個以上）", lambda r:r["gold"][LATE]["by_gap"]["32+"]["accuracy"]),
        ("bytes", "MiniPile   次バイトの損失（bits/byte、低いほど良い）",
         lambda r:r["bytes"]["carry"]["0-2048"]["bpb"]),
        ("dialogue", "SET/GET   正解履歴を与えた終盤の正答率", lambda r:r["gold"][LATE]["get_accuracy"]),
        ("selective", "128問連続コピー   1問ごとの全桁正解率", lambda r:r["copy"]["many"]["request_accuracy"]),
    ]
    levels = list(range(len(MODES)))
    for ax, (task, title, measure) in zip(axes.flat, specs, strict=True):
        runs = read(dest / f"{task}.json")["runs"]
        ax.set_title(title, fontsize=11, loc="left", pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e9ed")
        for side, spine in ax.spines.items():
            spine.set_visible(side in ("bottom", "left"))
            spine.set_color("#c2ccd5")
        ax.tick_params(length=0, pad=6, colors="#36445a")
        if task == "bytes":
            ax.set_ylim(2.75, 3.9)
        else:
            ax.set_ylim(-.03, 1.045)
            ax.set_yticks([0, .25, .50, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(levels, [f"{mode[1:]}層" for mode in MODES])
        ax.tick_params(labelbottom=True)
        ax.set_xlim(-.28, 3.28)
        for i, mode in enumerate(MODES):
            values = [measure(r) for r in runs[mode]]
            ax.vlines(i, min(values), max(values), lw=2, color=grey, alpha=.55)
            ax.scatter([i]*len(values), values, color=grey, s=19, zorder=3)
        for frozen, color, marker in ((False, blue, "o"), (True, orange, "D")):
            ys = [mean(measure(r["frozen"] if frozen else r) for r in runs[m]) for m in MODES]
            ax.plot(levels, ys, lw=1.6 if frozen else 2.5, color=color,
                    linestyle="--" if frozen else "-", zorder=4)
            ax.scatter(levels, ys, facecolor="none" if frozen else color,
                       edgecolor=color if frozen else "white", linewidth=1.4 if frozen else .8,
                       marker=marker, s=82 if frozen else 40, zorder=5)
    fig.suptitle("層数と文脈による進行量の効果", color="#163048", fontsize=17,
                 x=.09, y=.97, ha="left", fontweight="bold")
    handles = [Line2D([],[], color=blue, marker="o", label="学習した進行量（平均）"),
               Line2D([],[], color=orange, ls="--", marker="D", mfc="none", label="上位層の進行量を記号ごとに固定（平均）"),
               Line2D([],[], color=grey, marker="o", linestyle="none", label="学習した進行量（各seed）")]
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=3, bbox_to_anchor=(.5, .025))
    fig.savefig(dest / "depth.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, required=True)
    plot(**vars(p.parse_args()))
