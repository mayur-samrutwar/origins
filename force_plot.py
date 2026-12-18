"""Draw matched rate comparisons and the three predeclared electronic error tests."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path("evidence/forces")
INK = "#132f43"
MID = "#466174"
BASE = "#6876a9"
ENERGY = "#c36a23"
FORCE = "#00776a"
STYLES = (
    ("stage3", "Stage 3", BASE, "s"),
    ("energy", "Fresh energies", ENERGY, "^"),
    ("forces", "Energies + forces", FORCE, "o"),
)


def plot(dest):
    scores = json.loads((ROOT / "results.json").read_text())
    electronic = json.loads((ROOT / "checks.json").read_text())["summary"]
    fig = plt.figure(figsize=(13.4, 6.4), facecolor="white")
    gs = fig.add_gridspec(
        1, 2, width_ratios=(1.17, 1), left=0.08, right=0.965, wspace=0.36, top=0.704, bottom=0.22
    )
    left, right = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    fig.text(
        0.045,
        0.91,
        "Can quantum forces improve methyl capture predictions?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.045,
        0.843,
        "32,768 matched encounters per model and temperature   /   48 separate geometries for electronic validation",
        fontsize=12.5,
        color=MID,
    )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.set_facecolor("#f4f7fa")
        ax.grid(axis="x", color="#dae4ed", lw=0.8)
        ax.tick_params(colors=MID, length=0, pad=6, labelsize=10.5)
        for edge in ax.spines.values():
            edge.set_visible(False)
    left.set_title(
        "First passage to 2.60 Å within 4 ps",
        loc="left",
        pad=14,
        color=INK,
        weight="bold",
        fontsize=13,
    )
    right.set_title(
        "Held-out RMS error relative to target",
        loc="left",
        pad=14,
        color=INK,
        weight="bold",
        fontsize=13,
    )
    y = np.arange(3, -1, -1)
    ys = np.arange(2, -1, -1)
    for i, (key, _, color, marker) in enumerate(STYLES):
        rows = [d for d in scores["groups"] if d["model"] == key]
        xs = np.array([r["primary"]["k"] for r in rows]) * 1e11
        err = np.abs(np.array([r["primary"]["wilson95"] for r in rows]).T * 1e11 - xs)
        left.errorbar(
            xs, y + 0.255 - 0.175 * i, xerr=err, fmt=marker, color=color, ms=6, capsize=2.5, lw=1.6
        )
        test = electronic[key]
        metrics = [
            test["below_200_meV"]["rms"] / 0.005,
            test["all"]["radial_eV_A"]["rms"] / 0.05,
            test["all"]["other_eV_A"]["rms"] / 0.05,
        ]
        ypos = ys + 0.235 - 0.235 * i
        right.barh(ypos, metrics, height=0.158, color=color)
        for z, v in zip(ypos, metrics, strict=True):
            right.text(v + 0.045, z, f"{v:.2f}×", va="center", fontsize=10, color=INK)
    left.plot([r["fit"] * 1e11 for r in rows], y - 0.27, "D", color=INK, ms=6)
    for j in (0.5, 1.5, 2.5):
        left.axhline(j, lw=3, c="white")
        if j < 2:
            right.axhline(j, lw=3, c="white")
    left.set_yticks(y, [f"{r['T_K']} K" for r in rows])
    left.set_xlim(1.9, 6.05)
    left.set_ylim(-0.5, 3.5)
    left.set_xlabel("Rate  (10⁻¹¹ cm³ molecule⁻¹ s⁻¹)", fontsize=11, color=INK, labelpad=9)
    right.set_yticks(ys, ["Energy¹", "Radial force", "Other force"])
    right.set_xlim(0, max(1.6, right.get_xlim()[1] * 1.20))
    right.set_ylim(-0.5, 2.5)
    right.axvline(1, color=INK, ls="--", lw=1.3)
    right.set_xlabel("Error / target   ·   Below 1 passes", fontsize=11, color=INK, labelpad=9)
    legend = [
        Line2D([], [], lw=0, marker=m, color=c, ms=7, label=label) for _, label, c, m in STYLES
    ]
    legend.append(Line2D([], [], lw=0, marker="D", color=INK, ms=6, label="Sangwan fit"))
    fig.legend(
        handles=legend,
        ncol=4,
        loc="center left",
        bbox_to_anchor=(0.039, 0.094),
        handletextpad=0.35,
        columnspacing=1.0,
        frameon=False,
        fontsize=10.2,
        labelcolor=INK,
    )
    fig.text(0.05, 0.034, "Rate intervals show sampling uncertainty only.", fontsize=10, color=MID)
    fig.text(0.56, 0.088, "¹ Interactions below 0.2 eV in magnitude.", fontsize=10, color=MID)
    fig.text(
        0.56,
        0.034,
        "Targets are 5 meV for energy and 0.05 eV/Å for each force test.",
        fontsize=10,
        color=MID,
    )
    fig.savefig(dest, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    plot(p.parse_args().out)
