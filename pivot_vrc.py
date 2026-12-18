"""Canonical multifaceted VRC-TST for a pair of vibrating methyl radicals.

The rate is the equilibrium inward flux through the boundary of the union
of the four pivot spheres. There are no trajectory classifications here.
"""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, atomic_mass
from scipy.spatial.transform import Rotation

from flex_dynamics import TEMPS, digest
from flex_structure import KB, MASS, read, thermal
from pivot_fit import ROOT, load_model, save, sha
from pivot_run import Pivot, params

SELECT = 8192
EVALUATE = 32768
SEEDS = {"select": 871526, "evaluate": 2511369}
MU = MASS.sum() / 2
PIVOTS = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 1.0)
INNER = 2.60


def normal(x):
    """Hydrogen plane normal and sum of squared H derivatives of its z component."""
    u = x[:, 2] - x[:, 1]
    v = x[:, 3] - x[:, 1]
    n = np.cross(u, v)
    area = np.linalg.norm(n, axis=1)[:, None]
    if np.any(area < 1e-8):
        raise ArithmeticError("Ill-defined hydrogen plane")
    n /= area
    w = (np.array([0.0, 0.0, 1.0]) - n * n[:, 2, None]) / area
    g = np.cross(v, w)
    h = np.cross(w, u)
    return n, np.sum(g * g + h * h + (g + h) ** 2, axis=1)


def prefactor(t, s):
    # Surface area times one-sided Gaussian normal speed, event convention.
    return (
        4
        * math.pi
        * (s * 1.0e-10) ** 2
        * math.sqrt(Boltzmann * t / (2 * math.pi * MU * atomic_mass))
        * 1.0e6
        * 0.25
        * 0.5
    )


def minimum_radius(d):
    # The mean squared distance over the four pivot pairs is R_CC^2+2d^2.
    # At least one pivot pair is closer than or equal to that RMS distance.
    return math.sqrt(INNER**2 + 2 * d * d)


class Surfaces:
    def __init__(self, x, t, energy):
        if x.shape[1:] != (2, 4, 3) or not np.isfinite(x).all() or t <= 0:
            raise ValueError("Invalid configurations")
        self.x = x - x[:, :, :1]
        self.t = t
        self.energy = energy
        self.a, ga = normal(self.x[:, 0])
        self.b, gb = normal(self.x[:, 1])
        self.metric2 = MU * (ga + gb) / MASS[1]
        self.dot = np.sum(self.a * self.b, axis=1)

    def facets(self, d, s):
        for idx, r, _, _ in self.signed_facets(d, s):
            yield idx, r

    def signed_facets(self, d, s):
        if d < 0 or s < minimum_radius(d) - 1e-12:
            raise ValueError("Dividing surface does not enclose the capture region")
        # At zero offset all four facets coincide and must be counted once.
        if d == 0:
            yield np.arange(len(self.x)), np.broadcast_to([0.0, 0.0, s], (len(self.x), 3)), 1, 1
            return
        for i, j in itertools.product((-1, 1), repeat=2):
            za = i * self.a[:, 2]
            zb = j * self.b[:, 2]
            # Compare the other three squared pivot distances to s^2.
            mask = (
                (s * za + d >= 0)
                & (-s * zb + d >= 0)
                & (s * (za - zb) + 2 * d * (1 - i * j * self.dot) >= 0)
            )
            index = np.flatnonzero(mask)
            if len(index):
                r = d * (i * self.a[index] - j * self.b[index])
                r[:, 2] += s
                yield index, r, i, j

    def flux(self, d, s, detail=False):
        # At contact the chosen pivot separation points along +z by isotropy.
        # The flexible Cartesian kinetic metric includes H motion of both normals.
        metric = np.sqrt(2 * MU / MASS[0] + d * d * self.metric2)
        indices, positions = zip(*self.facets(d, s), strict=True)
        idx, r = np.concatenate(indices), np.concatenate(positions)
        x = self.x[idx]
        x[:, 1] += r[:, None]
        e = self.energy(x.reshape(-1, 8, 3))
        # Sum facets *within* an independent sample for the error estimate.
        with np.errstate(over="raise", invalid="raise"):
            values = np.bincount(idx, weights=np.exp(-e / (KB * self.t)), minlength=len(self.x))
        values *= metric * prefactor(self.t, s)
        if not np.isfinite(values).all() or values.mean() <= 0:
            raise ArithmeticError("Invalid canonical flux")
        result = {"offset_A": float(d), "separation_A": float(s), "k": float(values.mean())}
        if detail:
            se = float(values.std(ddof=1) / math.sqrt(len(values)))
            result.update(
                se=se,
                mc95=[result["k"] - 1.959964 * se, result["k"] + 1.959964 * se],
                n=len(values),
                facets=len(idx),
                min_energy_eV=float(e.min()),
                min_CC_A=float(np.min(np.linalg.norm(r, axis=1))),
                ess=float(values.sum() ** 2 / (values @ values)),
                largest_weight_fraction=float(values.max() / values.sum()),
            )
            return result, values
        return result


def search(surfaces):
    scan = {}

    def add(d, s):
        d, s = round(float(d), 6), round(float(s), 6)
        if 0 <= d <= 1.0 and minimum_radius(d) <= s <= 6.0 and (d, s) not in scan:
            scan[d, s] = surfaces.flux(d, s)

    for d in PIVOTS:
        add(d, math.ceil(10000 * minimum_radius(d)) / 10000)
        for s in np.arange(2.6, 6.01, 0.1):
            add(d, s)

    def best(zero):
        return min((v for (d, s), v in scan.items() if not zero or d == 0), key=lambda v: v["k"])

    for zero in (True, False):
        pick = best(zero)
        for delta in [0.0] if zero else np.arange(-0.05, 0.051, 0.0125):
            for ds in np.arange(-0.1, 0.101, 0.025):
                add(pick["offset_A"] + delta, pick["separation_A"] + ds)
    return {"variable": best(False), "carbon": best(True)}, list(scan.values())


def ensemble(engine, p, t, label, n):
    seed = SEEDS[label] + t
    rng = np.random.default_rng(seed)
    x, accept = thermal(read(), t, 2 * n, rng, energy_fn=lambda y: engine.energies(y, p, True))
    x = x @ Rotation.random(2 * n, random_state=rng).as_matrix()
    s = Surfaces(x.reshape(n, 2, 4, 3), t, lambda a: engine.energies(a, p))
    return s, {"n": n, "seed": seed, "acceptance": accept, "sha256": digest(x)}


def calculate(engine, p, t, metal=False):
    a, train = ensemble(engine, p, t, "select", SELECT)
    check = None
    if metal:
        before = engine.energy_count
        old = engine.surface_timer.value
        accelerated = Surfaces(a.x, t, lambda x: engine.surface_metal(x, p))
        selected, gpu_grid = search(accelerated)
        check = {
            "device": engine.device,
            "evaluations": engine.energy_count - before,
            "gpu_s": engine.surface_timer.value - old,
            "selected": selected,
        }
    # A full double-precision replay protects the variational selection from
    # any precision-dependent reordering. Evaluate held-out flux in float64.
    chosen, grid = search(a)
    if metal:
        keys = lambda row: (row["offset_A"], row["separation_A"])
        g = {keys(q): q["k"] for q in gpu_grid}
        errors = [abs(g[keys(q)] / q["k"] - 1) for q in grid if keys(q) in g]
        check.update(
            shared_surfaces=len(errors),
            max_relative_flux_error=max(errors),
            same_optima=all(keys(chosen[k]) == keys(selected[k]) for k in chosen),
        )
    b, test = ensemble(engine, p, t, "evaluate", EVALUATE)
    estimates = {}
    values = {}
    for label, pick in chosen.items():
        d, s = pick["offset_A"], pick["separation_A"]
        row, values[label] = b.flux(d, s, True)
        row.update(
            selection_k=pick["k"],
            offset_boundary=d in (0.0, 1.0),
            distance_boundary=(s - minimum_radius(d) < 0.001 or s == 6.0),
        )
        estimates[label] = row
    delta = values["variable"] - values["carbon"]
    return {
        "T_K": t,
        "metal_check": check,
        "select": train,
        "evaluate": test,
        "estimates": estimates,
        "paired_change": float(delta.mean()),
        "paired_se": float(delta.std(ddof=1) / math.sqrt(EVALUATE)),
        "scan": grid,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    engine = Pivot()
    p = params(load_model())
    rows = []
    for t in TEMPS:
        rows.append(calculate(engine, p, t, args.metal))
        print("Integrated", t, len(rows[-1]["scan"]), "surfaces", flush=True)
    save(
        args.out,
        {
            "model_sha256": sha(ROOT / "model.json"),
            "method": "classical canonical VRC-TST",
            "rows": rows,
        },
    )
