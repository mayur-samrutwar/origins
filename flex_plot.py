"""Render Stage 3 aggregate rates and two sampled 298 K approaches."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("evidence/flexible")
INK = "#152e43"
MUTED = "#4a6275"
TEAL = "#007971"
ORANGE = "#b45520"
PURPLE = "#6955ae"


def umbrella(x):
    edges = x[:, 1:4] - x[:, 0:1]
    normal = np.cross(edges[:, 1] - edges[:, 0], edges[:, 2] - edges[:, 0])
    return -np.sum(normal * edges.mean(axis=1), axis=1) / np.linalg.norm(normal, axis=1)


def plot(out):
    report = json.loads((ROOT / "results.json").read_text())
    fig = plt.figure(figsize=(13, 6.45), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.081,
        right=0.98,
        bottom=0.216,
        top=0.725,
        wspace=0.245,
        hspace=0.27,
        width_ratios=[1.10, 1],
    )
    ax = fig.add_subplot(gs[:, 0])
    top = fig.add_subplot(gs[0, 1])
    bot = fig.add_subplot(gs[1, 1], sharex=top)
    for a in (ax, top, bot):
        a.set_facecolor("#f4f7fa")
        a.set_axisbelow(True)
        a.grid(axis="x", color="#d7e3ea", lw=0.8)
        a.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)
        for edge in a.spines.values():
            edge.set_visible(False)
    fig.text(
        0.044,
        0.916,
        "Methyl capture remains below the high-pressure fit",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.044,
        0.853,
        "The larger basis raises the passage rate. Vibrations change individual paths, with a smaller effect on the average.",
        fontsize=12.5,
        color=MUTED,
    )
    ax.set_title(
        "First passage within 4 ps", loc="left", pad=15, color=INK, fontsize=14, weight="bold"
    )
    top.set_title(
        "Two flexible collisions at 298 K",
        loc="left",
        pad=15,
        color=INK,
        fontsize=14,
        weight="bold",
    )
    items = [
        ("small_rigid", "Rigid · cc-pVDZ", PURPLE, "s", 0.24),
        ("large_rigid", "Rigid · aug-cc-pVDZ", ORANGE, "^", 0.08),
        ("large_flex", "Flexible · aug-cc-pVDZ", TEAL, "o", -0.08),
        ("large_flex", "Sangwan fit", INK, "D", -0.24),
    ]
    for model, label, color, mark, dy in items:
        rows = [r for r in report["groups"] if r["model"] == model]
        y = np.arange(3, -1, -1) + dy
        if mark == "D":
            ax.plot([1e11 * r["fit"] for r in rows], y, mark, ms=6, color=color, label=label)
        else:
            xs = 1e11 * np.array([r["primary"]["k"] for r in rows])
            err = np.abs(1e11 * np.array([r["primary"]["wilson95"] for r in rows]).T - xs)
            ax.errorbar(
                xs, y, xerr=err, fmt=mark, ms=6, capsize=2.5, lw=1.4, color=color, label=label
            )
    ax.set_yticks(range(3, -1, -1), [f"{r['T_K']} K" for r in rows])
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlim(0.9, 6.1)
    ax.set_xlabel(
        "Event coefficient  (10⁻¹¹ cm³ molecule⁻¹ s⁻¹)", color=INK, labelpad=9, fontsize=11
    )
    for y in (0.5, 1.5, 2.5):
        ax.axhline(y, color="white", lw=3)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, -0.355),
        frameon=False,
        ncol=2,
        fontsize=9.9,
        labelcolor=INK,
        columnspacing=1,
    )
    with np.load(ROOT / "traces.npz", allow_pickle=False) as traces:
        for name, color, label in (
            ("298-pass-88", TEAL, "Crossing"),
            ("298-return-70", ORANGE, "Return"),
        ):
            x = traces[name]
            r = np.linalg.norm(x[:, 4] - x[:, 0], axis=1)
            time = np.arange(len(x)) - np.argmin(r)
            top.plot(time, r, color=color, lw=2.1, label=label)
            bot.plot(time, umbrella(x), color=color, lw=1.5)
    top.legend(loc="upper left", frameon=False, ncol=2, fontsize=10, labelcolor=INK)
    top.axhline(2.6, ls="--", lw=1, color=INK)
    top.text(74, 2.68, "2.60 Å", ha="right", fontsize=9, color=INK)
    top.set_ylim(2.42, 5.44)
    top.set_ylabel("C–C (Å)", color=INK, fontsize=10)
    top.tick_params(labelbottom=False)
    bot.set_xlim(-190, 80)
    bot.set_xticks([-150, -100, -50, 0, 50])
    bot.axhline(0, c=INK, lw=0.6, alpha=0.6)
    bot.set_ylabel("C height (Å)", color=INK, fontsize=10)
    bot.set_xlabel("Time from closest recorded approach (fs)", color=INK, labelpad=9, fontsize=11)
    fig.text(
        0.567,
        0.083,
        "C height measures bending relative to the three H atoms.",
        color=MUTED,
        fontsize=9.8,
    )
    fig.text(
        0.567,
        0.049,
        "Bars show 95% sampling intervals. Model error is excluded.",
        color=MUTED,
        fontsize=9.8,
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    plot(p.parse_args().out)
