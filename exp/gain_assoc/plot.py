"""Plot seed-level outcomes and learned layer profiles from verified JSON."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from exp.multihead_assoc.audit import read

from . import report

INK = "#193448"
BLUE = "#285f99"
TEAL = "#00776d"
ORANGE = "#b75022"
GRAY = "#60717c"
LABEL = {
    "control": "強化なし",
    "motion": "固定強化",
    "hybrid": "進行量×ゲート",
    "strength": "強度のみ",
    "focus": "集中度のみ",
    "both": "両方・ヘッド別",
    "shared": "両方・層内共有",
}
TASKS = {"selective": "連続コピー", "dialogue": "SET/GET", "pcfg": "PCFG", "bytes": "MiniPile"}


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, weight="bold", pad=12)
    ax.tick_params(colors=INK, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)


def comparison(dest, data):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    fig.subplots_adjust(left=0.14, right=0.975, bottom=0.102, top=0.85, wspace=0.41, hspace=0.36)
    fig.text(0.035, 0.942, "強化係数を学習したときの予測性能", fontsize=18, color=INK, weight="bold")
    fig.text(0.035, 0.895, "白丸が個々の学習 seed、ひし形が平均。各課題は別々に学習した。", color=GRAY)
    panels = [
        ("selective", "連続コピー   128問すべて正解した系列の割合", TEAL),
        ("dialogue", "SET/GET   終盤の自己生成正解率", TEAL),
        ("pcfg", "PCFG   終盤・間に32記号以上の閉じ記号正解率", BLUE),
        ("bytes", "MiniPile   次バイト予測の損失   ↓", ORANGE),
    ]
    for ax, (task, title, col) in zip(axes.flat, panels, strict=True):
        _style(ax, title)
        ax.grid(axis="x", color="#dce2e8", lw=0.75)
        stage = "reuse" if task == "selective" else "phase"
        for i, mode in enumerate(LABEL):
            rows = data[task]["runs"][stage][mode]
            if task == "selective":
                v = np.array([r["copy"]["many"]["all_exact"] / 128 for r in rows])
            elif task == "dialogue":
                v = np.array([r["feedback"]["late"]["exact_accuracy"] for r in rows])
            elif task == "pcfg":
                v = np.array([r["gold"]["32768-65536"]["by_gap"]["32+"]["accuracy"] for r in rows])
            else:
                v = np.array(data[task]["loss"][mode]["bpb"])
            color = GRAY if mode in report.BASELINES else col
            y = 6 - i
            ax.plot([v.min(), v.max()], [y, y], lw=1.5, color=color, alpha=0.55)
            ax.scatter(
                v,
                y + np.linspace(-0.2, 0.2, len(v)),
                s=19,
                facecolors="white",
                edgecolors=color,
                linewidths=1,
                zorder=3,
            )
            ax.scatter(
                [v.mean()], [y], s=48, marker="D", color=color, edgecolor="white", lw=0.65, zorder=4
            )
        ax.set_yticks(range(6, -1, -1), list(LABEL.values()))
        ax.axhline(3.5, color="#b1bfc7", lw=0.9, ls="--")
        ax.set_ylim(-0.5, 6.5)
        if task != "bytes":
            low = 0.6 if task == "pcfg" else 0
            ax.set_xlim(low - 0.03, 1.03)
            ax.set_xticks(np.linspace(low, 1, 5))
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_xlabel("bits / byte", color=GRAY)
    fig.text(
        0.035,
        0.019,
        "コピーは連結学習後、SET/GET と PCFG は位置 32,768〜65,535、MiniPile は状態を引き継いだ500文書。",
        color=GRAY,
        size=9.5,
    )
    fig.savefig(dest / "comparison.png", dpi=160)
    plt.close(fig)


def profiles(dest, data):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.19, top=0.745, wspace=0.22)
    fig.text(
        0.035,
        0.904,
        "層ごとの強化係数   両方をヘッド別に学習した場合",
        fontsize=16.5,
        color=INK,
        weight="bold",
    )
    fig.text(0.035, 0.826, "課題ごとに各層の4ヘッドと全学習 seed で平均。破線が初期値の1。", color=GRAY)
    for ax, key, title in zip(
        axes, ("strength", "focus"), ("書き込み強度 λ", "書き込み先の集中度 μ"), strict=True
    ):
        _style(ax, title)
        ax.grid(axis="y", color="#e7ecf0")
        ax.axhline(1, color="#687682", lw=1, ls="--")
        for (task, name), col, marker in zip(
            TASKS.items(), (TEAL, BLUE, "#835a91", ORANGE), "os^D", strict=True
        ):
            series = data[task]["gains"]["both"][key]["layer_means"]
            ax.plot(range(1, 5), series, label=name, color=col, marker=marker, ms=6, lw=2)
        ax.set_xticks(range(1, 5), ["第1層", "第2層", "第3層", "第4層"])
        ax.set_xlim(0.8, 4.2)
        low = min(min(s.get_ydata()) for s in ax.lines)
        high = max(max(s.get_ydata()) for s in ax.lines)
        ax.set_ylim(np.floor((low - 0.025) * 10) / 10, np.ceil((high + 0.02) * 10) / 10)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="lower center")
    fig.savefig(dest / "profiles.png", dpi=160)
    plt.close(fig)


def plot(dest):
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10})
    data = {t: read(dest / f"{t}.json") for t in TASKS}
    comparison(dest, data)
    profiles(dest, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=report.DOC)
    plot(**vars(parser.parse_args()))
