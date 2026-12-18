"""Draw the fixed primary benchmark from comparison.csv (optional Matplotlib)."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot(path, out):
    with path.open() as f:
        cases = [row for row in csv.DictReader(f) if row["tier"] == "primary"]
    if len(cases) != 11:
        raise ValueError("Incomplete table")
    ink, blue, muted, amber = "#142f43", "#006c88", "#647585", "#be4e21"
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 7.25), sharex=True, sharey="row", gridspec_kw={"height_ratios": [2.1, 1]}
    )
    fig.subplots_adjust(left=0.098, right=0.98, top=0.758, bottom=0.167, hspace=0.14, wspace=0.096)
    fig.text(0.055, 0.923, "Methyl recombination in helium", fontsize=21, weight="bold")
    fig.text(
        0.055,
        0.871,
        "The model overpredicts all 11 rates. Only one falls within the reported error band.",
        fontsize=13,
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            mfc="white",
            mec=ink,
            mew=1.65,
            color=ink,
            lw=1,
            ms=6,
            label="Wang et al.",
        ),
        Line2D([], [], color=blue, marker="D", ms=5, lw=2, label="Locked prediction"),
        Line2D([], [], color=muted, linestyle="--", lw=1.45, label="Existing gas network"),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.981, 0.976),
        ncol=3,
        frameon=False,
        fontsize=10,
        handlelength=2,
        columnspacing=1.8,
    )
    for i, t in enumerate((305, 515, 715)):
        sub = sorted([r for r in cases if float(r["T_K"]) == t], key=lambda r: float(r["pressure"]))
        p = np.array([float(r["pressure"]) for r in sub])
        measured, error, pred, network = [
            1.0e11 * np.array([float(r[k]) for r in sub])
            for k in ("observed", "error", "rate", "network")
        ]
        a, b = axes[:, i]
        for ax in (a, b):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dae3e7", linewidth=0.8)
            ax.set_facecolor("#f6f9fa")
            ax.set_xlim(0, 11.2)
            ax.tick_params(length=0, labelsize=10, pad=6)
            ax.set_xticks(range(0, 11, 2))
        a.set_title(f"{t} K", loc="left", fontsize=13, fontweight="bold", pad=10)
        a.set_ylim(0, 7.1)
        a.set_yticks([0, 2, 4, 6])
        a.plot(p, network, ls="--", lw=1.45, color=muted)
        a.plot(p, pred, lw=2, marker="D", ms=5, color=blue)
        a.errorbar(
            p,
            measured,
            yerr=error,
            fmt="o-",
            ms=6,
            mfc="white",
            mew=1.55,
            ecolor=ink,
            capsize=4,
            elinewidth=1.2,
            lw=0.95,
            color=ink,
        )
        b.axhline(0, color=muted, lw=0.9)
        band = 100 * error / measured
        diff = 100 * (pred / measured - 1.0)
        b.vlines(p, -band, band, lw=9, color="#b8ced7")
        b.scatter(
            p,
            diff,
            marker="D",
            s=37,
            edgecolor="white",
            linewidth=0.65,
            color=[amber if x > v else blue for x, v in zip(diff, band, strict=True)],
            zorder=5,
        )
        b.set_ylim(-21, 57)
        b.set_yticks([-20, 0, 20, 40], ["−20", "0", "+20", "+40"])
    axes[0, 0].set_ylabel("Rate coefficient\n(10⁻¹¹ cm³ molecule⁻¹ s⁻¹)", labelpad=12)
    axes[1, 0].set_ylabel("Prediction\nerror (%)", labelpad=12)
    fig.text(0.54, 0.083, "Helium pressure (Torr)", ha="center", fontsize=11)
    fig.text(
        0.055,
        0.027,
        "Bars show the errors in the MESMER compilation. Orange diamonds fall outside those bands. Lines join tested pressures.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(args.csv, args.out)
