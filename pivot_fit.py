"""Stage 5 energy functions and regression, independent of any kinetic data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flex_electronic import interaction
from flex_fit import describe, from_lines, predict
from flex_structure import features, read
from force_samples import ROOT as PREVIOUS
from force_validate import frozen

ROOT = Path("evidence/pivot")
MODES = ("stage4", "outer", "combined")
TRAINING = (
    PREVIOUS / "train.jsonl",
    PREVIOUS / "models.json",
    Path("evidence/flexible/methyl.json"),
    ROOT / "response.json",
    ROOT / "pairs_reference.jsonl",
    ROOT / "pairs_train.jsonl",
    ROOT / "monomers_train.jsonl",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, allow_nan=False, indent=2)
        out.write("\n")


def load_model():
    fitted = read(ROOT / "model.json")
    if fitted["sha256"] != {str(k): sha(k) for k in TRAINING}:
        raise ValueError("Training archive changed")
    return fitted


def distortions(x, r0):
    v = x[..., 1:, :] - x[..., :1, :]
    s = np.linalg.norm(v, axis=-1) - r0
    b = np.linalg.norm(np.roll(v, 1, axis=-2) - np.roll(v, -1, axis=-2), axis=-1)
    b -= b.mean(axis=-1, keepdims=True)
    n = np.cross(v[..., 1, :] - v[..., 0, :], v[..., 2, :] - v[..., 0, :])
    h2 = np.sum(n * v.mean(axis=-2), axis=-1) ** 2 / np.sum(n * n, axis=-1)

    def total(y):
        return y.sum(axis=-1)

    S = total(s)
    s2, b2, sb = total(s * s), total(b * b), total(s * b)
    t = s2 / 0.32**2 + b2 / 0.80**2 + h2 / 0.78**2
    terms = np.stack(
        [
            total(s * s * s),
            total(s**4),
            total(b * b * b),
            total(b**4),
            total(s * s * b),
            total(s * b * b),
            total(s * s * b * b),
            h2 * s2,
            h2 * b2,
            h2 * sb,
            h2**2,
            h2**3,
            S * h2,
            S * h2 * h2,
            S * s2,
            S * b2,
            S * sb,
            S**3,
            S * S * h2,
        ],
        axis=-1,
    )
    return terms / (1 + t**4)[..., None]


def correction(fitted):
    r0 = read()["r0_A"]
    w = np.asarray(fitted["internal"])
    return lambda xyz: distortions(xyz, r0) @ w


def regression(x, y):
    # Standardize columns. Each geometry (its energy and all force components)
    # belongs to one validation fold. Scaling is learned in each training fold.
    def solve(train, lam):
        a = x[train].reshape(-1, x.shape[-1])
        b = y[train].ravel()
        norm = np.linalg.norm(a, axis=0)
        z = a / norm
        return np.linalg.solve(z.T @ z + lam * np.eye(len(norm)), z.T @ b) / norm

    fold = np.arange(len(x)) % 4
    trials = []
    for lam in [1e-7, 1e-5, 0.001, 0.01, 0.1, 1.0, 10.0]:
        pred = np.empty_like(y)
        for k in range(4):
            mask = fold == k
            pred[mask] = x[mask] @ solve(~mask, lam)
        trials.append([lam, float(np.sqrt(np.mean((pred - y) ** 2)))])
    lam = min(trials, key=lambda p: p[1])[0]
    return solve(fold >= 0, lam).tolist(), {"ridge": lam, "validation": trials}


def fit_internal(rows):
    m = read()
    x = np.array([r["xyz_A"] for r in rows])
    h = 1e-5
    d = h * np.eye(12).reshape(12, 4, 3)

    def terms(xyz):
        base = features(xyz, m["r0_A"]) @ m["elastic"]
        return np.concatenate([base[..., None], distortions(xyz, m["r0_A"])], axis=-1)

    force = (terms(x[:, None] - d) - terms(x[:, None] + d)) / (2 * h)
    z = np.concatenate([terms(x)[:, None] * 10, force], axis=1)
    y = np.array([[10 * r["ump2_energy_eV"], *np.ravel(r["ump2_force_eV_A"])] for r in rows])
    return regression(z[:, :, 1:], y - z[:, :, 0])


def switch(r, lo, hi):
    t = np.clip((r - lo) / (hi - lo), 0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


def basis_terms(r, f):
    # Weighted isotropic and angular increments and a shorter exponential.
    u = (3.6 / r) ** 6
    return np.column_stack((u[:, None] * f[:, :5], u * f[:, 7], np.exp(-3 * (r - 3.6))))


def pair_energy(x, fitted, base):
    r, f = describe(x)
    e0 = predict(x, base)
    delta = basis_terms(r, f) @ fitted["basis"]
    far = (f[:, :5] @ fitted["q5"]) / r**5 - (f[:, :5] @ fitted["c6"]) / r**6
    near = e0 + switch(r, 2.60, 3.10) * delta
    v = switch(r, 4.6, 5.8)
    return ((1 - v) * near + v * far) * (1 - switch(r, 8.0, 10.0))


def fit_pair(rows, far):
    dz = {r["id"]: r for r in from_lines(PREVIOUS / "train.jsonl")}
    if len(rows) != 28 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete pair sample")
    target = []
    for g in rows:
        old = dz[g["id"]]
        if g["xyz_A"] != old["points"][0]["xyz_A"]:
            raise ValueError("Basis correction must use identical coordinates")
        target.append(interaction(g) - far - old["measurements"][0])
    r, f = describe(np.array([g["xyz_A"] for g in rows]))
    # Absolute errors at small separation otherwise dominate the outer points.
    scale = (r / 3.6) ** 6
    return regression(basis_terms(r, f) * scale[:, None], scale * np.asarray(target))


def build():
    frozen()
    response = read(ROOT / "response.json")["aug-cc-pvtz"]
    reference = {r["id"]: r for r in from_lines(ROOT / "pairs_reference.jsonl")}
    far = interaction(reference["tz-far"])
    coef, cv = fit_pair(from_lines(ROOT / "pairs_train.jsonl"), far)
    mono = from_lines(ROOT / "monomers_train.jsonl")
    if len(mono) != 192:
        raise ValueError("Incomplete internal sample")
    anh, internal_cv = fit_internal(mono)
    return {
        "sha256": {str(k): sha(k) for k in TRAINING},
        "q5": response["repulsion_eV_A5"],
        "c6": response["dispersion_eV_A6"],
        "basis": coef,
        "internal": anh,
        "basis_cv": cv,
        "internal_cv": internal_cv,
        "far_eV": far,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    save(a.out, build())
