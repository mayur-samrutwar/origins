"""Render the two predeclared rate estimates and their sampling intervals."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

INK = "#173145"
SECONDARY = "#465d71"
BLUE = "#006e72"
ORANGE = "#b24612"
FIT = "#526882"


def draw(out):
    root = Path("evidence/pivot")
    rows = json.loads((root / "results.json").read_text())["rows"]
    fig = plt.figure(figsize=(10.5, 5.55), facecolor="white")
    fig.text(0.068, 0.906, "Two estimates of methyl capture", fontsize=20, weight="bold", color=INK)
    fig.text(
        0.068, 0.85, "Event coefficient in 10⁻¹¹ cm³ molecule⁻¹ s⁻¹", fontsize=11.5, color=SECONDARY
    )
    ax = fig.add_axes([0.085, 0.205, 0.875, 0.52])
    ax.set_ylim(2.73, 7.48)
    ax.set_xlim(-0.5, 3.5)
    ax.set_yticks(range(3, 8))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e3e9", lw=0.75)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(range(4), labels=[f"{r['T_K']} K" for r in rows])
    ax.tick_params(axis="both", length=0, pad=7, labelsize=11, colors=INK)
    for i, row in enumerate(rows):
        ref = row["fit"] * 1.0e11
        width = ref * 0.43 / 5.66
        ax.add_patch(Rectangle((i - 0.35, ref - width), 0.7, 2 * width, color="#e1e7f0", lw=0))
        ax.plot([i - 0.35, i + 0.35], [ref] * 2, color=FIT, lw=1.8)
        ax.text(
            i + 0.31, ref + 0.065, f"{ref:.2f}", ha="right", va="bottom", color=INK, fontsize=10
        )
        for z, ci, marker, color, direction in (
            (row["trajectories"]["combined"]["primary"], "wilson95", "o", BLUE, -1),
            (row["vrc"], "mc95", "D", ORANGE, 1),
        ):
            y = z["k"] * 1.0e11
            a, b = [v * 1.0e11 for v in z[ci]]
            ax.errorbar(
                i,
                y,
                yerr=[[y - a], [b - y]],
                fmt=marker,
                ms=7,
                color=color,
                ecolor=color,
                capsize=5,
                elinewidth=1.8,
                capthick=1.5,
                zorder=5,
            )
            ax.text(
                i,
                b + 0.108 if direction > 0 else a - 0.108,
                f"{y:.2f}",
                ha="center",
                va="bottom" if direction > 0 else "top",
                color=color,
                fontsize=11,
                weight="bold",
            )
    artists = [
        Line2D([], [], marker="D", linestyle="", color=ORANGE, label="VRC-TST"),
        Line2D([], [], color=FIT, lw=2, label="Experimental fit"),
        Line2D([], [], marker="o", linestyle="", color=BLUE, label="Direct trajectories"),
    ]
    fig.legend(
        handles=artists,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.815),
        ncol=3,
        frameon=False,
        fontsize=11,
        labelcolor=INK,
        columnspacing=3.1,
    )
    fig.text(
        0.068,
        0.063,
        "Whiskers show 95% sampling intervals. Shading shows the published prefactor range.",
        fontsize=10.7,
        color=SECONDARY,
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    draw(p.parse_args().out)
