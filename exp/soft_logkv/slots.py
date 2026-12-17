"""Render dominant SET write slots alongside GET outcomes for the four tied4 seeds."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


INK, MUTED = "#152E43", "#445E74"
UNIQUE, SHARED = "#06766F", "#C04A1C"


def panel(fig, seed, keys, top, result):
    if len(keys) != 16 or len(set(keys)) != 16 or len(top) != 16:
        raise ValueError("Expected 16 keys in each of 16 streams")
    used, collided = Counter(), Counter()
    for stream in top:
        slots = Counter(stream)
        for key, slot in zip(keys, stream, strict=True):
            if not 0 <= slot < 32:
                raise ValueError("Expected slot indices 0 through 31")
            used[key, slot] += 1
            if slots[slot] > 1:
                collided[key, slot] += 1
    distinct = median(len(set(stream)) for stream in top)

    left, base = .055 + .49 * (seed % 2), .532 - .405 * (seed // 2)
    fig.text(left, base + .327, f"Seed {seed}", size=15, weight="bold", color=INK)
    fig.text(left+.077, base + .33, f"Median distinct slots   {distinct:g}    ·    "
             f"{sum(collided.values())}/{sum(used.values())} writes shared a top slot",
             fontsize=10, color=MUTED)
    for j, (label, row) in enumerate((("Late GET", result["windows"]["32768-65536"]),
                                      ("Held keys", result["stress"]))):
        n, k = row["questions"], row["correct"]
        fig.text(left + j*.225, base + .295, f"{label}    {k/n:.2%}    ({k:,}/{n:,})",
                 color=INK, size=11.4, weight="bold")

    ax = fig.add_axes((left, base, .426, .267))
    ax.set(xlim=(0, 32), ylim=(16, 0))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=8.4, colors=MUTED)
    ax.set_xticks([s + .5 for s in range(32)], range(32))
    ax.set_yticks([i + .5 for i in range(len(keys))], keys)
    ax.set_xlabel("Slot ID", color=MUTED, fontsize=10, labelpad=4)
    ax.set_ylabel("Key ID", color=MUTED, fontsize=10, labelpad=4)
    for i, key in enumerate(keys):
        for slot in range(32):
            count = used[key, slot]
            color = (SHARED if collided[key, slot] else UNIQUE) if count else "#EEF3F6"
            ax.add_patch(Rectangle((slot, i), 1, 1, fc=color, ec="white", lw=.94))
            if count:
                ax.text(slot + .5, i + .5, str(count), va="center", ha="center",
                        color="white", fontsize=8.4, weight="bold")


def plot(folder):
    probes = json.loads((folder / "probe.json").read_text())["runs"]
    runs = json.loads((folder / "audit.json").read_text())["runs"]
    fig = plt.figure(figsize=(15.5, 11.4), facecolor="white")
    fig.text(.035, .962, "SoftLogKV   /   SET write slots across four training seeds",
             color=INK, weight="bold", size=21)
    fig.text(.035, .927, "The tied4 model writes to four slots. Each cell counts the streams in which "
             "that slot received the largest write weight for a key’s initial SET.", size=11.4, color=MUTED)
    for x, label, color in ((.035, "Never shared the top slot with another key", UNIQUE),
                            (.445, "Shared the top slot with another key in at least one stream", SHARED)):
        fig.add_artist(Rectangle((x, .894), .011, .015, transform=fig.transFigure, fc=color))
        fig.text(x + .017, .895, label, size=10.6, color=color, weight="bold")
    for seed in range(4):
        name = f"dialogue-tied4-{seed}"
        p = probes[name]
        panel(fig, seed, p["keys"], p["top"], runs[name]["result"])
    fig.text(.035, .042, "Each grid covers 16 keys × 16 held-key streams. Distinct slots and collisions "
             "are computed within each stream using only the highest-weight slot.", size=10.5, color=MUTED)
    fig.text(.035, .017, "Late GET covers positions 32,768–65,536 in the standard test. Held keys are "
             "queried after 5,500 turns without access. Both scores require the value and end-of-turn token.",
             size=10.5, color=MUTED)
    fig.savefig(folder / "slots.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
