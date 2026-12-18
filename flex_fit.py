"""Two differentiable methyl entrance potentials trained exclusively on electronic energies."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from capture_extension import extended
from capture_rates import potential
from capture_surface import BASIS as SMALL
from capture_surface import LARGE, MONOMER, REF, geometry
from ethane_model import HCM
from flex_structure import ROOT, electron_volt

DIM = 15
ORDER = 5
PAIR = np.triu_indices(DIM)


def describe(x):
    u = x[:, 4] - x[:, 0]
    r = np.linalg.norm(u, axis=1)
    axis = u / r[:, None]

    def group(start, end):
        v = x[:, start + 1 : start + 4]
        normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        height = ((x[:, start] - v.mean(axis=1)) * normal).sum(axis=1)
        length = np.linalg.norm(v - x[:, start, None, :], axis=2).sum(axis=1)
        ch = np.exp(2 * (r[:, None] - np.linalg.norm(v - x[:, end, None, :], axis=2) - 1))
        return normal, height, length, ch

    n, h, l, ca = group(0, 4)
    m, g, q, cb = group(4, 0)
    a = (n * axis).sum(axis=1)
    b = (m * axis).sum(axis=1)
    c = (n * m).sum(axis=1)
    d = np.linalg.norm(x[:, 1:4, None, :] - x[:, None, 5:8, :], axis=-1)
    hh = np.exp(2 * (r[:, None, None] - d - 1.5))
    va = ca.sum(axis=1)
    vb = cb.sum(axis=1)
    # All features are invariant to hydrogen permutations and fragment exchange.
    f = np.stack(
        [
            np.ones_like(r),
            a * a + b * b,
            a * a * b * b,
            c * c,
            a * b * c,
            va + vb,
            (ca * ca + cb * cb).sum(axis=1),
            hh.sum(axis=(1, 2)),
            (hh * hh).sum(axis=(1, 2)),
            (va - vb) * (a * a - b * b),
            h * a - g * b,
            c * (h * b - g * a),
            l + q - 6 * 1.089560042109199,
            h * h + g * g,
            h * a * b * b - g * b * a * a,
        ],
        axis=1,
    )
    return r, f


def design(x):
    r, f = describe(x)
    angular = f[:, PAIR[0]] * f[:, PAIR[1]]
    radial = np.exp(-0.9 * (r[:, None] - 2.6) * np.arange(1, ORDER + 1))
    return (angular[:, :, None] * radial[:, None, :]).reshape(len(r), -1)


def fit_matrix(x, y, small=False):
    """Ridge selected on electronic training folds alone. Never use rates."""
    a = design(x)
    # Reduce leverage of the few hardest repulsive geometries.
    w = 1.0 / (0.035 + 0.5 * np.abs(y))
    use = np.maximum(*PAIR) < 10 if small else np.ones(len(PAIR[0]), bool)
    use = np.repeat(use, ORDER)
    scale = np.tile([0.18, 0.5, 1.0, 1.0, 0.6], len(PAIR[0]))
    # Preserve a smooth surface for combinations of angular descriptors.
    scale *= np.repeat(np.where(PAIR[0] == 0, 1.0, 0.35), ORDER)
    a = a[:, use] * scale[None, use]
    aw = a * w[:, None]
    yw = y * w
    # Group the rigid surfaces by orientation, so adjacent radii cannot leak.
    if small:
        folds = np.arange(len(y)) % 4
    else:
        folds = np.arange(len(y)) % 5
    values = []
    for factor in (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        errors = []
        for i in np.unique(folds):
            mask = folds == i
            beta = regularized(aw[~mask], yw[~mask], factor)
            errors.extend((aw[mask] @ beta - yw[mask]).tolist())
        values.append([factor, float(np.sqrt(np.mean(np.square(errors))))])
    lam = min(values, key=lambda v: v[1])[0]
    b = np.zeros(len(scale))
    b[use] = regularized(aw, yw, lam) * scale[use]
    return b, {"lambda": lam, "validation": values}


def regularized(x, y, lam):
    if len(x) < x.shape[1]:
        return x.T @ solve(x @ x.T + lam * np.eye(len(x)), y, assume_a="pos")
    return solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y, assume_a="pos")


def initial_data():
    table = extended()
    eq = np.array(json.loads(MONOMER.read_text())["xyz_A"])
    result = {}
    for basis in (SMALL, LARGE):
        keys = sorted(
            (k for k in table if k[0] == basis and k[1] != REF), key=lambda k: (k[1], k[2])
        )
        xs = np.stack([geometry(eq, table[k]["unit_cube"], k[1]) for k in keys])
        ys = np.array([potential(table, k) * HCM / electron_volt for k in keys])
        result[basis] = (xs, ys)
    return result


def from_lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def corrections(large, rows, far):
    x, y = large
    return (
        np.concatenate((x, np.array([a["xyz_A"] for a in rows]))),
        np.r_[y, [a["interaction_eV"] - far for a in rows]],
    )


def model(result, basis="large"):
    return np.array(result[basis]).reshape(-1)


def predict(x, coef):
    r = np.linalg.norm(x[:, 4] - x[:, 0], axis=1)
    t = np.clip((r - 6.0) / 2.0, 0.0, 1.0)
    return (design(x) @ coef) * (1.0 - t**3 * (10 + t * (-15 + 6 * t)))


def error(u, y):
    diff = u - y
    return {
        "n": len(y),
        "rms_eV": float(np.sqrt(np.mean(diff**2))),
        "max_eV": float(abs(diff).max()),
        "median_eV": float(np.median(abs(diff))),
        "mean_eV": float(diff.mean()),
    }


def train(reference=ROOT / "reference.jsonl"):
    old = initial_data()
    x, y = old[SMALL]
    small, details = fit_matrix(x, y, True)
    rows = from_lines(ROOT / "train.jsonl")
    if len(rows) != 384 or any(r["role"] not in ("flex", "rigid") for r in rows):
        raise ValueError("Expected training set only")
    ref = from_lines(reference)
    far = next(p["interaction_eV"] for p in ref if p["id"] == "dz-far")
    p, q = corrections(old[LARGE], rows, far)
    diff = q - design(p) @ small
    correction, meta = fit_matrix(p, diff)
    return {
        "small": small.tolist(),
        "large": (small + correction).tolist(),
        "small_cv": details,
        "correction_cv": meta,
        "small_in_sample": error(design(x) @ small, y),
        "large_in_sample": error(design(p) @ (small + correction), q),
        "far_eV": far,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT / "reference.jsonl")
    args = parser.parse_args()
    output = train(args.reference)
    with args.out.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    print(output["small_in_sample"], output["large_in_sample"])
