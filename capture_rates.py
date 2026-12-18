"""Energy-resolved spherical transition surfaces for methyl radical capture.

All surface energies are in wavenumbers and radii in angstroms. The scorer
lives in a separate module. No empirical association rate enters the calculation.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.constants import h, torr
from scipy.special import logsumexp

from capture_surface import (
    BASIS,
    MONOMER,
    RADII,
    REF,
    ROOT,
    file_for,
    jobs,
    samples,
)
from ethane_model import (
    EH,
    HCM,
    KB,
    SINGLET,
    UNORDERED,
    Model,
    collision,
    depth_cm,
    mass,
    molecules,
    oscillator_counts,
    rotor,
    weights,
)


def key(r):
    return (r["basis"], r["distance_A"], r["tag"])


def record_energy(row, kind="cp"):
    def total(k):
        return row[k]["cas_Eh"] + (0.0 if kind == "cas" else row[k]["correlation_Eh"])

    if kind == "raw":
        return total("pair")
    if kind not in ("cp", "cas"):
        raise ValueError("Unknown electronic method")
    return total("pair") - total("A") - total("B")


def potential(table, item, kind="cp"):
    ref = table[item[0], REF, "face"]
    return (record_energy(table[item], kind) - record_energy(ref, kind)) * EH / HCM


def expected(extra=()):
    for kind in ("main", "check", "subset"):
        yield from jobs(kind)
    if extra:
        if set(extra).intersection(RADII):
            raise ValueError("Extra radii must be new")
        yield from jobs("main", extra)


def validate(records, extra=(), *, plan=None):
    table = {}
    digest = hashlib.sha256(MONOMER.read_bytes()).hexdigest()
    for r in records:
        idx = key(r)
        if idx in table or r["monomer_sha256"] != digest:
            raise ValueError(f"Duplicated or stale calculation {idx}")
        for name, spin in (("pair", 0.0), ("A", 0.75), ("B", 0.75)):
            part = r[name]
            if not abs(part["spin_squared"] - spin) < 1.0e-6 or not math.isfinite(
                part["cas_Eh"] + part["correlation_Eh"]
            ):
                raise ValueError(f"Invalid electronic state at {idx}")
        table[idx] = r
    planned = list(expected(extra) if plan is None else plan)
    if len(planned) != len(table):
        raise ValueError("Grid incomplete or unexpected records")
    for p in planned:
        if key(p) not in table or p["unit_cube"] != table[key(p)]["unit_cube"]:
            raise ValueError(f"Sampling changed {p}")
    return table


def load(path=ROOT / "surface.jsonl", extra=()):
    with path.open() as fh:
        return validate((json.loads(line) for line in fh), extra)


def pack(folder, out, extra=()):
    table = validate((json.loads(file_for(folder, j).read_text()) for j in expected(extra)), extra)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as fh:
        for x in table.values():
            fh.write(json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n")


def surface(table, radii=RADII, kind="cp", group=None, half=False):
    names = [
        name
        for name, _ in samples()
        if (group is None or name.startswith(f"g{group}-"))
        and (not half or int(name.split("-")[1]) < 16)
    ]
    if not names:
        raise ValueError("Empty orientation set")
    return np.asarray(radii), np.array(
        [[potential(table, (BASIS, r, k), kind) for k in names] for r in radii]
    )


def coefficients(m):
    a = m["CH3"]
    mu = mass(a, a)
    area = math.pi * 1.0e-20
    capture_factor = SINGLET * UNORDERED * area * math.sqrt(8 * HCM / (math.pi * mu))
    wavelength_cubed = (h / math.sqrt(2 * math.pi * mu * HCM)) ** 3
    return capture_factor, (2 * rotor(a)) ** 2 / wavelength_cubed


def crossing(grid, energies):
    """Integrate the eight quadratic tangential and rotational momenta.

    The positive part applies separately to each sampled configuration.
    Average angles first. Minimize the aggregate flux over radii only.
    """
    radii, values = grid
    if (
        len(values) != len(radii)
        or values.ndim != 2
        or values.shape[1] == 0
        or not np.all(np.isfinite(values))
        or not np.all(np.diff(radii) > 0.0)
        or not radii[0] > 0
    ):
        raise ValueError("Expected a finite rectangular grid with increasing radii")
    rows = []
    for radius, orientations in zip(radii, values, strict=True):
        tmp = np.maximum(energies[:, None] - orientations[None, :], 0.0)
        np.square(tmp, out=tmp)
        rows.append(radius**2 * np.einsum("ij,ij->i", tmp, tmp) / (24 * len(orientations)))
    return np.stack(rows)


def entrance(grid, m, T, step, n):
    if not (100 <= T <= 1000 and step > 0.0 and n >= 2):
        raise ValueError("Invalid temperature or energy grid")
    theta = KB * T / HCM
    E = (np.arange(n) + 0.5) * step
    radii, values = grid
    factor, phase = coefficients(m)
    all_flux = crossing(grid, E)
    surface_index = all_flux.argmin(axis=0)
    short = all_flux.min(axis=0)
    # Spectator vibrations are added after the variational minimization.
    vib = oscillator_counts(m["CH3"]["frequencies_cm"] * 2, step, n)
    states = np.convolve(short, vib)[:n]
    thermal = np.exp(-E / theta)
    population = states * thermal
    total = population.sum()
    if not total > 0.0:
        raise ArithmeticError("No incoming flux in this window")
    qvib = vib @ np.exp(-np.arange(n) * step / theta)
    high = factor * step * total / (theta**4.5 * qvib)
    forward = population / total
    reverse_numerator = factor * phase * step * states
    # The canonical surface includes negative total energies. It gives
    # a useful upper comparison for the energy-resolved flux.
    fixed = 2 * np.log(radii) + logsumexp(-values / theta, axis=1) - math.log(values.shape[1])
    canonical = factor * math.sqrt(theta) * math.exp(float(fixed.min()))
    contributions = np.bincount(surface_index, weights=short * thermal, minlength=len(radii))
    contributions /= contributions.sum()
    diagnostics = {
        "high_cm3_s": float(high * 1.0e6),
        "canonical_cm3_s": canonical * 1.0e6,
        "canonical_radius_A": float(radii[fixed.argmin()]),
        "fraction_by_radius": contributions.tolist(),
        "inner_fraction": float(contributions[0]),
        "outer_fraction": float(contributions[-1]),
    }
    return forward, reverse_numerator, high, diagnostics


def levels(T, step=10.0, cut=40.0):
    if not (math.isfinite(T) and 100 <= T <= 1000 and step >= 3 and cut >= 20.0):
        raise ValueError("Invalid temperature, grid or cutoff")
    n = math.ceil(cut * KB * T / HCM / step) + 1
    if n > 5000:
        raise ValueError("Grid too large")
    return n


def limit(grid, m, T, step=10.0, cut=40.0):
    return entrance(grid, m, T, step, levels(T, step, cut))[-1]


class CaptureModel(Model):
    """Use Stage 1 helium collisions and linear solver with the new entrance."""

    def __init__(self, grid, m, T, step=10.0, cut=40.0):
        n = levels(T, step, cut)
        self.temperature = T
        self.m = m
        self.step = step
        tau = KB * T / HCM / step
        start = round(depth_cm(m) / step - 0.25)
        if start <= 0:
            raise ArithmeticError("No bound ethane well")
        size = n + start
        p = m["C2H6"]
        vib = oscillator_counts(p["frequencies_cm"], step, size)
        rest = np.convolve(vib, weights(0.5, size))[:size]
        density = np.cumsum(rest)
        self.flux, reverse, self.high, self.diagnostics = entrance(grid, m, T, step, n)
        self.diss = reverse / (rotor(p) * step**1.5 * density[start:])
        self.P, self.down, self.overflow, row_error, qerr = collision(rest, density, start, n, tau)
        self.eq = density[start:] * np.exp(-np.arange(n) / tau)
        self.diagnostics.update(
            step_cm=step, cut_kT=cut, levels=n, row_error=row_error, quadrature_error=qerr
        )
        self._spectrum = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    build = sub.add_parser("pack")
    build.add_argument("folder", type=Path)
    build.add_argument("out", type=Path)
    build.add_argument("--extra", nargs="+", type=float, default=[])
    run = sub.add_parser("run")
    run.add_argument("--temperature", type=float, required=True)
    run.add_argument("--torr", type=float, nargs="+", required=True)
    run.add_argument(
        "--refined", action="store_true", help="Use the post-score 256-orientation grid"
    )
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.folder, args.out, args.extra)
    else:
        if args.refined:
            from capture_extension import extended, grid

            view = grid(extended())
        else:
            view = surface(load())
        model = CaptureModel(view, molecules(), args.temperature)
        print("torr,high_cm3_molecule_s,rate_cm3_molecule_s,conditional")
        for p in args.torr:
            result = model.rate(torr * p, "He", fast=len(args.torr) >= 8)
            print(p, model.high * 1.0e6, result["rate"], result["conditional"], sep=",")
