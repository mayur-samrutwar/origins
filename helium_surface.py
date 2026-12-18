"""Symmetry-preserving interpolation of the fixed-geometry He–C2H6 potential."""

import hashlib
import json

import numpy as np
from scipy.constants import physical_constants
from scipy.interpolate import CubicSpline

from helium_points import ETHANE, POLAR, RADII, ROOT, TWIST, selected, vector

HARTREE = physical_constants["Hartree energy in eV"][0]
SCALE = 0.005
# C3 rotations and reflection in the xz plane preserve d=Re(x+iy)^3.
# Inversion changes the signs of z and d together.
TERMS = [(p, q) for q in range(5) for p in range(13 - 3 * q) if (p + q) % 2 == 0]


def read(path, fit=True):
    data = {}
    with path.open() as f:
        for line, case in zip(f, selected(fit), strict=True):
            row = json.loads(line)
            if (
                (row["name"], row["R_A"], row["mu"], row["phi_rad"]) != case
                or row["density_fit"] != fit
                or row["sha256"] != hashlib.sha256(ETHANE.read_bytes()).hexdigest()
            ):
                raise ValueError("Mismatched surface sample")
            energy = (sum(row["pair"]) - sum(row["ethane"]) - sum(row["helium"])) * HARTREE
            data[row["name"]] = energy
    return {k: v - data["ref"] for k, v in data.items()}


def angular(directions):
    x, y, z = directions.T
    d = x * (x * x - 3 * y * y)
    return np.array([z**p * d**q for p, q in TERMS]).T


def fit(data):
    # Only quadrature nodes enter the interpolation. The 64 test points
    # are never added to the fit, even if an error is large.
    _, w = np.polynomial.legendre.leggauss(2 * POLAR)
    weights = np.sqrt(np.repeat(w[POLAR:], TWIST))
    train = [c for c in selected(True) if c[0].startswith("surface-")]
    directions = np.array([vector(u, v) for _, _, u, v in train[: POLAR * TWIST]])
    x = angular(directions)
    y = np.array([data[c[0]] for c in train]).reshape(len(RADII), -1).T
    a, _, rank, _ = np.linalg.lstsq(
        x * weights[:, None], np.arcsinh(y / SCALE) * weights[:, None], rcond=None
    )
    if rank != len(TERMS):
        raise ArithmeticError("Incomplete angular basis")
    return CubicSpline(RADII, a.T, axis=0, extrapolate=False)


def evaluate(curve, x):
    r = float(np.linalg.norm(x))
    if r < RADII[0]:
        raise ValueError("Outside inner surface")
    if r >= RADII[-1]:
        return 0.0, np.zeros(3)
    n = x / r
    a, b, z = n
    d = a * (a * a - 3 * b * b)
    A = curve(r)
    val = dr = dz = dd = 0.0
    for (p, q), v, w in zip(TERMS, A, curve(r, 1), strict=True):
        t = z**p * d**q
        val += v * t
        dr += w * t
        if p:
            dz += v * p * z ** (p - 1) * d**q
        if q:
            dd += v * q * z**p * d ** (q - 1)
    grad = np.array([3 * (a * a - b * b) * dd, -6 * a * b * dd, dz])
    potential = SCALE * np.sinh(val)
    force = -SCALE * np.cosh(val) * (n * dr + (grad - n * (grad @ n)) / r)
    if r > RADII[-2]:
        delta = RADII[-1] - RADII[-2]
        t = (r - RADII[-2]) / delta
        switch = 1.0 - t**3 * (10.0 + t * (-15.0 + 6.0 * t))
        force = switch * force + n * (30 * t**2 * (1 - t) ** 2 / delta) * potential
        potential *= switch
    return potential, force


def audit():
    data = read(ROOT / "points.jsonl")
    direct = read(ROOT / "direct.jsonl", False)
    curve = fit(data)
    checks = []
    for name, r, u, v in selected(True):
        if not name.startswith("test-"):
            continue
        pred, _ = evaluate(curve, r * vector(u, v))
        checks.append(
            {
                "point": name,
                "r_A": r,
                "qm_eV": data[name],
                "model_eV": float(pred),
                "error_eV": float(pred - data[name]),
            }
        )
    out = {
        "tests": checks,
        "terms": TERMS,
        "direct_minus_df_eV": {k: v - data[k] for k, v in direct.items() if k != "ref"},
    }
    for label, cap in (("all", np.inf), ("below_200_meV", 0.2), ("below_50_meV", 0.05)):
        err = np.array([abs(c["error_eV"]) for c in checks if c["qm_eV"] < cap])
        out[label] = {
            "n": len(err),
            "median_abs_eV": float(np.median(err)),
            "rms_eV": float(np.sqrt(np.mean(err**2))),
            "max_abs_eV": float(max(err)),
        }
    return out


if __name__ == "__main__":
    output = audit()
    with (ROOT / "interpolation.json").open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    print({k: v for k, v in output.items() if k not in ("tests", "terms")})
