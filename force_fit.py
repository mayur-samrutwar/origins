"""Fit matched updates to the Stage 3 entrance surface, with or without force observations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from flex_electronic import interaction
from flex_fit import (
    LARGE,
    PAIR,
    corrections,
    describe,
    design,
    from_lines,
    initial_data,
    model,
)
from flex_structure import ROOT as OLD
from flex_structure import read
from force_quantum import jobs, observables, subset
from force_samples import ROOT, STEP

MODELS = ("stage3", "energy", "forces")
LAMBDAS = np.logspace(-2, 5, 8)
RADII = {"all": [0.18, 0.5, 1.0, 1.0, 0.6], "short": [0.0, 0.5, 1.0, 1.0, 0.6]}


def load_set(kind):
    rows = subset(kind)
    labels = from_lines(ROOT / (kind + ".jsonl"))
    n = {"train": 96, "fine": 24, "test": 48}[kind]
    if len(rows) != n or len(labels) != n or len({(r["seed"], r["index"]) for r in rows}) != n:
        raise ValueError("Incomplete or duplicated trajectory sample")
    fine = kind == "fine"
    step = STEP / 2 if fine else STEP
    values = []
    for row, label in zip(rows, labels, strict=True):
        if row["id"] != label["id"] or label["step_A"] != step:
            raise ValueError("Label mismatch")
        for q, d in zip(jobs(row, fine), label["points"], strict=True):
            if (
                q["id"] != d["id"]
                or q["basis"] != d["basis"]
                or q["role"] != d["role"]
                or not np.allclose(q["xyz_A"], d["xyz_A"], atol=1e-12, rtol=0)
                or abs(interaction(d) - d["interaction_eV"]) > 1e-10
                or max(abs(d[a]["spin2"] - s) for a, s in (("pair", 0.0), ("A", 0.75), ("B", 0.75)))
                > 1e-6
            ):
                raise ValueError("Quantum provenance or spin mismatch")
        obs = observables(label["points"], step)
        if not np.allclose(obs, label["measurements"], rtol=0, atol=1e-9):
            raise ValueError("Projected forces inconsistent with energies")
        values.append(obs)
    return rows, np.asarray(values)


def fields(rows, step=1e-5):
    """Design for energy and the two negative directional derivatives at each center."""
    x = np.array([r["xyz_A"] for r in rows])
    if np.any(np.linalg.norm(x[:, 0] - x[:, 4], axis=1) + step >= 6.0):
        raise ValueError("Use raw design only inside the switch")
    a = [design(x)]
    for name in ("radial", "other"):
        shift = step * np.array([r[name] for r in rows])
        a.append((design(x - shift) - design(x + shift)) / (2 * step))
    return np.stack(a, axis=1)


def scales(x, radial, balance):
    # Same fixed descriptor space as Stage 3. Use old geometries only to
    # define optionally rescaled feature units, with a floor for rare terms.
    angular = np.where(PAIR[0] == 0, 1.0, 0.35)
    if balance:
        f = describe(x)[1]
        typical = np.sqrt(np.mean(f * f, axis=0)).clip(min=0.1)
        angular /= np.sqrt(typical[PAIR[0]] * typical[PAIR[1]])
    return np.outer(angular, RADII[radial]).ravel()


def denominators(energy):
    # Fixed scales in eV and eV/A. Avoid giving highly repulsive points
    # undue leverage, while retaining a finite weight near zero energy.
    u = np.abs(energy)
    return np.column_stack([0.005 + 0.03 * u, 0.05 + 0.08 * u, 0.05 + 0.08 * u])


def path(aw, yw, penalties):
    # All ridge strengths from one symmetric decomposition, using the
    # smaller of the sample and coefficient spaces.
    if len(aw) < aw.shape[1]:
        val, U = eigh(aw @ aw.T, check_finite=True)
        projected = U.T @ yw
        left = aw.T @ U
    else:
        val, U = eigh(aw.T @ aw, check_finite=True)
        projected = U.T @ (aw.T @ yw)
        left = U
    if val.min() < -1.0e-5:
        raise ArithmeticError("Non-positive training Gram matrix")
    return left @ (projected[:, None] / (val.clip(min=0)[:, None] + np.asarray(penalties)))


def solve(anchor, prior, a, y, scale, force_weight, train, penalties):
    ax, ay = anchor
    width = 3 if force_weight else 1
    fresh = a[train, :width, :].reshape(-1, len(prior))
    target = y[train, :width].ravel()
    w = (np.array([1.0, force_weight, force_weight]) / denominators(y[train, 0]))[:, :width].ravel()
    mixed = np.vstack([ax, fresh])
    weights = np.r_[0.5 / denominators(ay)[:, 0], w]
    response = np.r_[ay, target] - mixed @ prior
    change = path(mixed * weights[:, None] * scale, weights * response, penalties)
    return prior[:, None] + scale[:, None] * change


def update(reference, prior, rows, obs, forces):
    # Keep whole trajectory labels together. No electronic test data,
    # kinetic reference or scattering statistics participate in the fit.
    x, old_y = reference
    anchor = design(x), old_y
    t = np.array([r["T_K"] for r in rows])
    a = fields(rows)
    width = 3 if forces else 1
    y = obs[:, :width]
    scales_y = denominators(y[:, 0])[:, :width]
    results = []
    for radial in RADII:
        for balance in (False, True):
            scale = scales(x, radial, balance)
            for fw in (0.5, 1.0, 2.0, 4.0) if forces else (0.0,):
                residual = np.empty((len(rows), width, len(LAMBDAS)))
                for held in np.unique(t):
                    coef = solve(anchor, prior, a, y, scale, fw, t != held, LAMBDAS)
                    residual[t == held] = a[t == held, :width, :] @ coef - y[t == held, :, None]
                score = np.mean((residual / scales_y[:, :, None]) ** 2, axis=(0, 1))
                rms = np.sqrt(np.mean(residual**2, axis=0))
                for i, lam in enumerate(LAMBDAS):
                    results.append(
                        {
                            "radial": radial,
                            "balanced": balance,
                            "force_weight": fw,
                            "lambda": float(lam),
                            "cv_loss": float(score[i]),
                            "cv_rms": rms[:, i].tolist(),
                        }
                    )
    best = min(results, key=lambda r: r["cv_loss"])
    scale = scales(x, best["radial"], best["balanced"])
    coef = solve(
        anchor, prior, a, y, scale, best["force_weight"], np.ones(len(t), bool), [best["lambda"]]
    )[:, 0]
    return {"large": coef.tolist(), "selected": best, "cv": results}


def train():
    old = read(OLD / "potential.json")
    prior = model(old)
    ref = corrections(initial_data()[LARGE], from_lines(OLD / "train.jsonl"), old["far_eV"])
    rows, obs = load_set("train")
    if len(ref[1]) != 420 or any(r["role"] != "train" for r in rows):
        raise ValueError("Unexpected training data")
    models = {"stage3": {"large": prior.tolist()}}
    for key in MODELS[1:]:
        models[key] = update(ref, prior, rows, obs, key == "forces")
        print(key, models[key]["selected"], flush=True)
    sources = [
        OLD / "potential.json",
        OLD / "train.jsonl",
        ROOT / "train_geometry.jsonl",
        ROOT / "train.jsonl",
    ]
    return {
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "far_eV": old["far_eV"],
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    output = train()
    with args.out.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
