"""Draw all observed training seeds; no pooling of independent learning failures."""

import argparse
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from exp.multihead_assoc.audit import LATE, read

from . import factory, report

LABELS = {
    "control": "現行方式",
    "erase": "追加消去",
    "sparse": "疎化3動作",
    "motion": "進行量",
    "replace": "学習ゲート",
    "hybrid": "進行量×ゲート",
}
TEAL, ORANGE, INK = "#007674", "#C05C17", "#1B3249"


def points(ax, data, color, dy=0):
    for i, mode in enumerate(factory.PAIRED):
        xs = data[mode]
        y = 5 - i + dy
        offsets = [(j - (len(xs) - 1) / 2) * 0.085 for j in range(len(xs))]
        ax.plot([min(xs), max(xs)], [y, y], lw=1.6, color=color, alpha=0.45)
        ax.scatter(
            xs,
            [y + v for v in offsets],
            s=24,
            facecolors="white",
            edgecolors=color,
            linewidths=1.25,
            zorder=3,
        )
        ax.scatter(
            [mean(xs)], [y], s=41, marker="D", color=color, edgecolors="white", linewidths=0.6, zorder=4
        )


def panel(ax, title, rate=True):
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=12, fontweight="bold")
    ax.set_yticks(range(5, -1, -1), [LABELS[m] for m in factory.PAIRED])
    ax.set_ylim(-0.55, 5.55)
    ax.grid(axis="x", color="#dce2e8", lw=0.7)
    for edge in ax.spines.values():
        edge.set_visible(False)
    for y in range(6):
        ax.axhline(y - 0.5, color="#eef2f4", lw=0.8, zorder=-1)
    ax.tick_params(colors=INK, length=0, pad=7)
    if rate:
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def plot(dest):
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.25))
    fig.subplots_adjust(left=0.125, right=0.97, bottom=0.135, top=0.85, wspace=0.4, hspace=0.36)
    fig.text(0.03, 0.948, "連想記憶の上書き方法と予測性能", fontsize=18, fontweight="bold", color=INK)
    fig.text(
        0.03,
        0.905,
        "4層・4ヘッド　共通の重みの初期値をそろえて比較　｜　学習seedはSET/GETで4本、ほかは2本",
        fontsize=11,
        color="#4a6078",
    )
    ax = axes[0, 0]
    panel(ax, "連続コピー　128問をすべて正解した割合")
    runs = read(dest / "selective.json")["runs"]
    for branch, col, dy in [("sync", ORANGE, 0.16), ("reuse", TEAL, -0.16)]:
        points(
            ax,
            {k: [v["copy"]["many"]["series_accuracy"] for v in runs[branch][k]] for k in factory.PAIRED},
            col,
            dy,
        )
    for ax, task, title, fn in [
        (
            axes[0, 1],
            "dialogue",
            "SET/GET　終盤の自己生成完全一致率",
            lambda v: v["feedback"]["late"]["exact_accuracy"],
        ),
        (
            axes[1, 0],
            "pcfg",
            "PCFG　間に32記号以上ある閉じ記号の正答率",
            lambda v: v["gold"][LATE]["by_gap"]["32+"]["accuracy"],
        ),
        (
            axes[1, 1],
            "bytes",
            "MiniPile　bits/byte（低いほど良い）",
            lambda v: v["bytes"]["carry"]["0-2048"]["bpb"],
        ),
    ]:
        panel(ax, title, task != "bytes")
        runs = read(dest / f"{task}.json")["runs"]["phase"]
        points(ax, {k: [fn(v) for v in runs[k]] for k in factory.PAIRED}, INK)
        if task == "bytes":
            ax.margins(x=0.1)
        elif task == "pcfg":
            ax.set_xticks([0.7, 0.8, 0.9, 1])
            ax.set_xlim(0.69, 1.01)
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker="D", color=INK, label="平均"),
            Line2D([], [], ls="", marker="o", mfc="white", color=INK, label="各学習seed"),
            Line2D([], [], color=ORANGE, lw=3, label="連続コピー・通常学習"),
            Line2D([], [], color=TEAL, lw=3, label="連続コピー・4系列連結学習"),
        ],
        loc="lower center",
        frameon=False,
        ncol=4,
        bbox_to_anchor=(0.5, 0.018),
    )
    fig.savefig(dest / "comparison.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=report.DOC)
    plot(p.parse_args().dest)
