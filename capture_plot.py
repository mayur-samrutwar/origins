"""Draw both Stage 2 comparisons from archived rate tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from capture_surface import ROOT

INK = "#183348"
MUTED = "#556b7b"
A = "#b0562f"
B = "#007b78"
C = "#695ba9"
COLORS = (B, A, C)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def points(rows, key):
    return np.array([float(r[key]) for r in rows])


def plot(out):
    a, b = [json.loads((ROOT / file).read_text()) for file in ("results.json", "refined.json")]
    measured = table(ROOT / "pressure.csv")
    finer = table(ROOT / "refined.csv")
    bath = table(ROOT.parent / "helium" / "transfer.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6))
    fig.subplots_adjust(left=0.055, right=0.982, bottom=0.23, top=0.696, wspace=0.32)
    fig.text(
        0.043,
        0.89,
        "Can the simulator predict ethane formation?",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.043,
        0.815,
        "The temperature trend changes direction. The errors in absolute rates grow.",
        fontsize=13,
        color=MUTED,
    )
    for ax in axes:
        ax.set_facecolor("#f5f8fa")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e3e9", lw=0.8)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
    left, mid, right = axes
    for ax, name in zip(
        axes,
        ("High-pressure rate", "11 helium measurements", "Helium energy transfer"),
        strict=True,
    ):
        ax.set_title(name, fontsize=13, weight="bold", color=INK, pad=12, loc="left")
    for frame, key, style, clr, name in [
        (a, "fit", "o-", INK, "Reference fit"),
        (a, "stage1", "s--", MUTED, "Stage 1"),
        (a, "stage2", "d--", A, "Stage 2"),
        (b, "stage2", "o-", B, "Refined grid"),
    ]:
        sub = frame["reference_fit"]
        left.plot(
            points(sub, "T_K"),
            points(sub, key) * 1.0e11,
            style,
            color=clr,
            ms=4.5,
            lw=1.8,
            label=name,
        )
    left.set(xlim=(257, 755), ylim=(0, 9), xticks=[300, 400, 500, 600, 700], yticks=[0, 2, 4, 6, 8])
    left.set_xlabel("Temperature (K)", color=INK, labelpad=10)
    left.set_ylabel("10⁻¹¹ cm³ molecule⁻¹ s⁻¹", color=INK)
    left.legend(
        ncol=2, frameon=False, fontsize=8.8, loc="lower center", columnspacing=1.0, labelcolor=INK
    )
    x = np.arange(len(measured))
    e = points(measured, "error") / points(measured, "observed")
    mid.axhline(1.0, color=INK, lw=0.8)
    mid.vlines(x, 1.0 - e, 1.0 + e, color="#b5cbd7", lw=8)
    for rows, key, shift, marker, clr in [
        (measured, "stage1", -0.16, "s", MUTED),
        (measured, "stage2", 0.0, "d", A),
        (finer, "stage2", 0.16, "o", B),
    ]:
        mid.scatter(
            x + shift,
            points(rows, key) / points(rows, "observed"),
            color=clr,
            marker=marker,
            s=31,
            linewidths=0.5,
            edgecolors="white",
            zorder=3,
        )
    for j in (2.5, 6.5):
        mid.axvline(j, color="white", lw=3)
    mid.set(
        ylim=(0, 1.65),
        yticks=[0, 0.5, 1, 1.5],
        xticks=[1, 4.5, 8.5],
        xticklabels=["305 K", "515 K", "715 K"],
    )
    mid.set_xlabel("Increasing pressure within groups", color=INK, labelpad=10)
    mid.set_ylabel("Predicted / measured", color=INK)
    right.axhline(1.0, color=INK, lw=1.1, ls="--")
    for T, color, marker in zip((305, 515, 715), COLORS, ("o", "d", "s"), strict=True):
        rows = [z for z in bath if int(z["T_K"]) == T]
        ratio = points(rows, "ratio")
        low = points(rows, "wilson_low") / points(rows, "statistical")
        high = points(rows, "wilson_high") / points(rows, "statistical")
        right.errorbar(
            points(rows, "excess_meV"),
            ratio,
            yerr=[ratio - low, high - ratio],
            fmt=marker + "-",
            ms=5,
            capsize=3,
            color=color,
            label=f"{T} K",
            lw=1.6,
        )
    right.set(ylim=(0, 1.11), xlim=(3, 68), xticks=[10, 30, 60], yticks=[0, 0.25, 0.5, 0.75, 1.0])
    right.set_xlabel("Energy to remove (meV)", color=INK, labelpad=10)
    right.set_ylabel("Rotor / statistical coefficient", color=INK)
    right.legend(
        frameon=True,
        facecolor="#f5f8fa",
        edgecolor="none",
        framealpha=1,
        fontsize=9,
        loc="upper right",
        labelcolor=INK,
    )
    fig.text(
        0.043,
        0.052,
        "Left and center use the same color key. Pale bars show reported measurement errors. The separate rotor check shows 95% sampling intervals.",
        fontsize=10.3,
        color=MUTED,
    )
    fig.savefig(out, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    plot(parser.parse_args().out)
