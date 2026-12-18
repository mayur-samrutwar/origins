"""Equilibrium, MP2 force constants, and thermal methyl geometries in isolation."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, atomic_mass, c, electron_volt, physical_constants
from scipy.optimize import minimize_scalar

ROOT = Path("evidence/flexible")
MASS = np.array([12.0, 1.00782503223, 1.00782503223, 1.00782503223])
CONV = atomic_mass * 1.0e10 / electron_volt
HARTREE = physical_constants["Hartree energy in eV"][0]
KB = Boltzmann / electron_volt
BASIS = "aug-cc-pvdz"


def planar(r, h=0.0):
    a, b = math.sqrt(r * r - h * h), math.sqrt(3.0) / 2.0
    return np.array([[0.0, 0.0, 0.0], [a, 0.0, -h], [-a * 0.5, a * b, -h], [-a * 0.5, -a * b, -h]])


def features(x, r0):
    """Invariant local coordinates. h is signed distance to the hydrogen plane."""
    v = x[..., 1:, :] - x[..., 0:1, :]
    s = np.linalg.norm(v, axis=-1) - r0
    a, b, d = np.moveaxis(v, -2, 0)
    edges = np.linalg.norm(np.stack([b - d, d - a, a - b], axis=-2), axis=-1)
    y = edges - edges.mean(axis=-1, keepdims=True)
    normal = np.cross(b - a, d - a)
    h = -np.sum(normal * v.mean(axis=-2), axis=-1) / np.linalg.norm(normal, axis=-1)
    u = s.sum(axis=-1)
    return np.stack(
        (
            0.5 * np.sum(s * s, axis=-1),
            0.5 * u * u,
            0.5 * np.sum(y * y, axis=-1),
            np.sum(s * y, axis=-1),
            0.5 * h * h,
            h**4,
            u * h * h,
        ),
        axis=-1,
    )


def hessian(fun, x, h):
    """Symmetric energy second differences including mixed derivatives."""
    a = np.eye(x.size).reshape(-1, *x.shape) * h
    return (
        fun(x + a[:, None] + a[None, :])
        + fun(x - a[:, None] - a[None, :])
        - fun(x + a[:, None] - a[None, :])
        - fun(x - a[:, None] + a[None, :])
    ) / (4 * h * h)


def force_constants(x, dx):
    from pyscf import mp

    from ethane_inputs import BOHR, reference

    def gradient(q):
        mf = reference(list("CHHH"), q, BASIS)
        calc = mp.MP2(mf, frozen=1)
        calc.kernel()
        return calc.nuc_grad_method().kernel() * HARTREE * 1.0e-10 / BOHR

    mat = np.array(
        [
            ((gradient(x + d) - gradient(x - d)) / (2 * dx)).ravel()
            for d in dx * np.eye(x.size).reshape(-1, *x.shape)
        ]
    )
    return 0.5 * (mat + mat.T), float(np.max(abs(mat - mat.T)))


def energy(x):
    from pyscf import mp

    from ethane_inputs import reference

    mf = reference(list("CHHH"), x, BASIS)
    obj = mp.MP2(mf, frozen=1)
    obj.kernel()
    return float(obj.e_tot * HARTREE)


def spectrum(mat):
    m = np.repeat(MASS, 3)
    vals = np.linalg.eigvalsh(mat / np.sqrt(np.outer(m, m)))
    if vals[6] <= 0 or max(abs(vals[:6])) > 1.0e-3:
        raise ArithmeticError("Unstable or non-stationary methyl reference")
    return np.sqrt(vals[6:] / CONV) * 1.0e15 / (2 * np.pi * c * 100.0)


def build():
    import pyscf

    opt = minimize_scalar(
        lambda r: energy(planar(r)), bounds=(1.0, 1.15), method="bounded", options={"xatol": 1.0e-7}
    )
    if not opt.success:
        raise ArithmeticError("Optimization failed")
    r = opt.x
    x = planar(r)
    print("Optimized", r, flush=True)
    mat, asym = force_constants(x, 0.001)
    basis = hessian(lambda y: features(y, r), x, 1.0e-5)[:, :, :5]
    coeff, _, rank, _ = np.linalg.lstsq(basis.reshape(-1, 5), mat.ravel(), rcond=None)
    if rank != 5:
        raise ArithmeticError("Incomplete force basis")
    reconstructed = basis @ coeff
    extra = []
    for change in (-0.025, 0.0, 0.025):
        e0 = energy(planar(r + change))
        for h in (0.08, 0.14, 0.2, 0.26):
            delta = energy(planar(r + change, h)) - e0
            extra.append([h, change, delta])
    z = np.array(extra)
    height, stretch, de = z.T
    y = (de - 0.5 * coeff[4] * height**2) / height**2
    X = np.stack([height**2, 3 * stretch], axis=1)
    higher = np.linalg.lstsq(X, y, rcond=None)[0]
    if higher[0] < 1.5 * higher[1] ** 2 / (coeff[0] + 3 * coeff[1]):
        raise ArithmeticError("Unbounded quartic energy")
    return {
        "basis": BASIS,
        "method": "frozen-core UMP2",
        "pyscf": pyscf.__version__,
        "r0_A": r,
        "xyz_A": x.tolist(),
        "energy_Eh": opt.fun / HARTREE,
        "hessian_eV_A2": mat.tolist(),
        "asymmetry_eV_A2": asym,
        "step_A": 0.001,
        "frequencies_cm": spectrum(mat).tolist(),
        "local_frequencies_cm": spectrum(reconstructed).tolist(),
        "elastic": np.r_[coeff, higher].tolist(),
        "umbrella_h_dr_delta_eV": extra,
        "umbrella_max_abs_eV": float(np.max(abs((X @ higher - y) * height**2))),
    }


def read(path=ROOT / "methyl.json"):
    return json.loads(path.read_text())


def cartesian(q):
    r, s, t, a, b, w = np.moveaxis(q, -1, 0)
    out = np.zeros((*q.shape[:-1], 4, 3))
    out[..., 1, 0] = r
    out[..., 2, 0] = s * np.cos(a)
    out[..., 2, 1] = s * np.sin(a)
    out[..., 3, 0] = t * np.cos(b)
    out[..., 3, 1] = -t * np.sin(b) * np.cos(w)
    out[..., 3, 2] = t * np.sin(b) * np.sin(w)
    return out


def thermal(mol, T, n, rng, iterations=48, energy_fn=None):
    # Independence Metropolis in internal coordinates, with exact Cartesian volume.
    r = mol["r0_A"]
    k = np.asarray(mol["elastic"])
    eq = np.array([r, r, r, 2 * np.pi / 3, 2 * np.pi / 3, 0.0])
    H = hessian(lambda q: features(cartesian(q), r) @ k, eq, 1.0e-5)
    L = np.linalg.cholesky(np.linalg.inv(H) * KB * T)

    def proposal():
        z = rng.normal(size=(n, 6))
        q = eq + z @ L.T
        lengths = q[:, :3]
        sin = np.sin(q[:, 3:5])
        good = (lengths > 0).all(axis=1) & (sin > 0).all(axis=1) & (abs(q[:, 5]) < np.pi)
        xyz = cartesian(q)
        log_jac = 2 * np.log(abs(lengths)).sum(axis=1) + np.log(abs(sin)).sum(axis=1)
        potential = features(xyz, r) @ k if energy_fn is None else energy_fn(xyz)
        log_w = log_jac + 0.5 * np.sum(z * z, axis=1) - potential / (KB * T)
        return xyz, np.where(good, log_w, -np.inf)

    xyz, w = proposal()
    accepted = 0
    for _ in range(iterations):
        y, v = proposal()
        take = np.log(rng.random(n)) < v - w
        accepted += int(take.sum())
        xyz[take] = y[take]
        w[take] = v[take]
    if not np.isfinite(w).all():
        raise ArithmeticError("Invalid internal coordinates")
    return xyz, accepted / (iterations * n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = build()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as fh:
        json.dump(data, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(data["frequencies_cm"], data["elastic"], flush=True)
