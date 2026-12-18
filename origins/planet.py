"""Short-exposure atmospheric photochemistry with an exact integer atom inventory.

All state variables are species populations, resolved by zenith angle and height.
Radiation and rate coefficients are double precision. Integer reaction extents
make conservation independent of the rounding of the computed rate coefficients.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from time import perf_counter

import numpy as np
from ruamel.yaml import YAML
from scipy.constants import Avogadro, Boltzmann

from .column import GASES, M
from .solar import INPUT, spectral, transport
from .weak_absorption import repair

EARTH_TARGET = 225 * 10**42
MECHANISM = INPUT / "photo/zahnle_earth.yaml"
DZ_M = 1000.0
ROUND = np.frompyfunc(round, 1, 1)


@dataclass(frozen=True)
class Settings:
    atoms: int | None = EARTH_TARGET
    surface_bar: float | None = None
    radius_km: float = 6371.0
    gravity: float = 9.81
    co2: float | None = None
    profile: str = "archive"
    angles: int = 8
    seconds: float = 1.0
    steps: int = 4
    albedo: float = 0.2
    sun: float = 1.0
    bin_nm: float = 0.1

    def check(self):
        if (self.atoms is None) == (self.surface_bar is None):
            raise ValueError("Specify one inventory constraint, total atoms or surface pressure")
        if self.atoms is not None and (
            type(self.atoms) is not int or not 10**30 <= self.atoms <= 10**55
        ):
            raise ValueError("Supply a positive integer atmospheric inventory in [1e30,1e55]")
        for name in ("radius_km", "gravity", "surface_bar"):
            value = getattr(self, name)
            if value is not None and not (0 < value < math.inf):
                raise ValueError(f"Invalid {name}")
        if not (0 <= self.albedo <= 1 and 0 <= self.sun <= 10 and 0 < self.seconds <= 60):
            raise ValueError("Require 0–1 albedo, 0–10 solar scale and 0–60 seconds")
        if not (
            type(self.angles) is int
            and type(self.steps) is int
            and 1 <= self.angles <= 32
            and 1 <= self.steps <= 512
        ):
            raise ValueError("Require 1–32 daylight nodes and 1–512 steps")
        if self.co2 is not None and not 0 <= self.co2 < 1:
            raise ValueError("CO2 must be a mole fraction")


def unpack(eq):
    """Convert an input channel to net integer stoichiometry."""
    left, right = eq.split(" => ")
    net = Counter(right.split(" + "))
    net.subtract(k for k in left.split(" + ") if k != "hv")
    return {name: count for name, count in net.items() if count}


@lru_cache(None)
def chemistry():
    # The source specifies rate k = A T^b exp(-Ea/T), in cm3 molecule^-1 s^-1.
    src = YAML(typ="safe").load(MECHANISM)
    formulas = {s["name"]: s["composition"] for s in src["species"]}
    reactions = {}
    for r in src["reactions"]:
        eq = r["equation"]
        if not eq.startswith("O1D + ") or "(+ M)" in eq:
            continue
        partner = eq.split()[2]
        if partner not in {"H2", "CH4", "CO", "H2O", "O2", "N2", "CO2", "O3"}:
            continue
        a = r["rate-constant"]
        reactions[eq.replace("<=>", "=>")] = (partner, float(a["A"]), float(a["b"]), float(a["Ea"]))
    if len(reactions) != 9:
        raise ValueError("Unexpected O(1D) reaction set")
    return formulas, reactions


def elemental(counts):
    formulas, _ = chemistry()
    result = Counter()
    for name, n in counts.items():
        for el, k in formulas[name].items():
            result[el] += int(n) * k
    return dict(sorted(result.items()))


def species_totals(state, labels):
    return {s: int(state[..., j].sum()) for j, s in enumerate(labels)}


def _split(n, weights):
    """Deterministic integer apportionment using high precision cumulative boundaries."""
    total = sum(weights)
    previous = cumulative = 0
    for weight in weights:
        cumulative += weight
        end = round(n * cumulative / total)
        yield end - previous
        previous = end


def allocate(col, weights, target, labels):
    """Allocate one integer atmosphere from the vertically varying number profile."""
    gas_n = len(GASES)
    state = np.zeros((len(weights), len(col), len(labels)), dtype=object)
    size = [sum(chemistry()[0][s].values()) for s in GASES]
    with localcontext() as ctx:
        ctx.prec = 85
        shape = [[Decimal.from_float(float(x)) for x in row] for row in col]
        gas_weight = list(map(sum, zip(*shape)))
        total = sum(a * n for a, n in zip(size, gas_weight))
        gas_counts = [round(n * target / total) for n in gas_weight]
        # Resolve integer parity with one abundant triatomic molecule. Put
        # the remaining few nuclei into N2 before splitting by height/angle.
        residual = target - sum(a * n for a, n in zip(size, gas_counts))
        if residual % 2:
            k = max((i for i in range(gas_n) if size[i] == 3), key=lambda i: gas_counts[i])
            gas_counts[k] += 1
            residual -= 3
        gas_counts[0] += residual // 2
        areas = [Decimal.from_float(float(x)) for x in weights]
        for j, n in enumerate(gas_counts):
            if not n:
                continue
            for k, count in enumerate(_split(n, [r[j] for r in shape])):
                state[:, k, j] = list(_split(count, areas))
    if state.min() < 0 or sum(elemental(species_totals(state, labels)).values()) != target:
        raise ArithmeticError("Initial integer allocation failed")
    return state


def _partition(total, parts):
    """Allocate a fixed number of excited-state decays among competing channels."""
    s = parts.sum(axis=-1)
    if not np.isfinite(s).all() or np.any(s <= 0):
        raise ArithmeticError("Invalid decay rates")
    counts = ROUND(np.asarray(total, dtype=float)[..., None] * (parts / s[..., None]))
    # Float rate errors belong on the dominant channel, never on an absent trace species.
    idx = np.indices(total.shape)
    counts[(*idx, parts.argmax(axis=-1))] += total - counts.sum(axis=-1)
    return counts


class Atmosphere:
    def __init__(self, settings=Settings(), threads=0):
        if not isinstance(threads, int) or not 0 <= threads <= 64:
            raise ValueError("Use 0 for NumPy or 1–64 CPU threads")
        self.threads = threads
        settings.check()
        self.settings = settings
        self.area = 4 * math.pi * (1000 * settings.radius_km) ** 2
        x, w = np.polynomial.legendre.leggauss(settings.angles)
        # Integrate over a sunlit hemisphere with dA=2*pi*R^2*dmu, plus the dark half.
        self.mu = np.r_[0.0, (x + 1) / 2]
        self.fraction = np.r_[0.5, w / 4]
        self.areas = self.area * self.fraction
        self.vol_cm3 = self.areas[:, None] * DZ_M * 1.0e6
        (air, wave, _, _, photons, _, branches, _, self.sigma, self.ray) = spectral(
            settings.bin_nm, settings.profile, True
        )
        self.z = air["z"]
        self.T = air["T"]
        self.photons = photons * settings.sun
        self.incident = math.pi * (settings.radius_km * 1000) ** 2 * float(self.photons.sum())
        self.bins = len(wave)
        self.photo = list(branches)
        self.channels = np.stack([v[1] for v in branches.values()])
        self.parents = np.array([v[0] for v in branches.values()])
        formulas, self.quench = chemistry()
        self.equations = self.photo + list(self.quench) + ["O1D => O"]
        used = set().union(*(unpack(r) for r in self.equations))
        self.species = GASES + sorted(used - set(GASES))
        self.index = {s: i for i, s in enumerate(self.species)}
        self.elements = sorted(set().union(*(formulas[s] for s in self.species)))
        self.formula = np.array(
            [[formulas[s].get(el, 0) for el in self.elements] for s in self.species], dtype=object
        )
        self.stoich = np.array(
            [[unpack(r).get(s, 0) for s in self.species] for r in self.equations], dtype=object
        )
        if np.any(self.stoich @ self.formula):
            raise ArithmeticError("Unbalanced reaction in mechanism")
        self.groups = [np.flatnonzero(self.parents == j) for j in np.unique(self.parents)]
        self.coeff = np.stack(
            [A * self.T**b * np.exp(-e / self.T) for _, A, b, e in self.quench.values()], axis=-1
        )
        self.partners = [self.index[name] for name, _, _, _ in self.quench.values()]
        mix = air["x"].copy()
        if settings.co2 is not None:
            mix[:, 0] += mix[:, 1] - settings.co2
            mix[:, 1] = settings.co2
        if np.any(mix < 0) or np.any(mix[:, 0] < 1e-6):
            raise ValueError("Composition must leave N2 in every layer")
        col = air["density"][:, None] * mix * (DZ_M * 100.0)
        sizes = np.array(self.formula[: len(GASES)].sum(axis=1), dtype=float)
        self.raw_atoms = float(col.sum(axis=0) @ sizes * 1.0e4 * self.area)
        self.raw_pressure_bar = float(col.sum(axis=0) @ M * settings.gravity / (Avogadro * 10.0))
        if settings.atoms is None:
            self.target = round(self.raw_atoms * settings.surface_bar / self.raw_pressure_bar)
        else:
            self.target = settings.atoms
        self.scale = self.target / self.raw_atoms
        self.pressure_bar = self.raw_pressure_bar * self.scale
        if not 0.01 <= self.scale <= 100:
            raise ValueError("Requested inventory is incompatible with the archived profile scale")
        self.initial = allocate(col, self.fraction, self.target, self.species)
        self.baseline = self.initial @ self.formula
        self.reset()

    def reset(self):
        self.state = self.initial.copy()
        self.events = np.zeros((*self.state.shape[:2], len(self.equations)), dtype=object)
        self.nstep = 0
        self.history = []
        self.photon_error = 0.0
        self.largest_fraction = 0.0
        self.snapshot()

    def snapshot(self):
        totals = species_totals(self.state, self.species)
        inventory = elemental(totals)
        if (
            self.state.min() < 0
            or sum(inventory.values()) != self.target
            or not np.array_equal(self.state @ self.formula, self.baseline)
        ):
            raise ArithmeticError("Negative number or elemental imbalance in a cell")
        self.history.append(
            dict(
                seconds=self.nstep * self.settings.seconds / self.settings.steps,
                atoms=self.target,
                **totals,
            )
        )

    def light_rates(self):
        """Recompute transmission from current molecular columns, including self-shielding."""
        shape = (*self.state.shape[:2], len(self.photo))
        j = np.zeros(shape)
        if self.incident == 0:
            return j
        common = None
        # cm^-2. Secondary products other than the archived gases are optically thin here.
        cols = np.asarray(self.state[..., : len(GASES)], dtype=float) / (
            self.areas[:, None, None] * 1.0e4
        )
        for ring in range(1, len(self.mu)):
            mu = self.mu[ring]
            if self.nstep == 0 and common is not None:
                ab, ray = common
            else:
                ab = cols[ring] @ self.sigma
                ray = cols[ring] @ self.ray
                common = ab, ray
            if self.threads:
                from .sky_native import solve

                field, residual = solve(
                    ab, ray, self.photons, mu, self.settings.albedo, self.threads
                )
            else:
                p = transport(ab, ray, mu, self.settings.albedo)
                repair(p, ab, ray, mu)
                residual = (
                    p["lost"].sum(0)
                    + (1 - self.settings.albedo) * (p["direct"][0] + p["down"][0])
                    + p["up"][-1]
                    - 1
                )
                field = np.divide(
                    p["lost"] * (mu * self.photons), ab, out=np.zeros_like(ab), where=ab > 0
                )
            err = float(abs(residual) @ self.photons / self.photons.sum())
            if not math.isfinite(err) or err > 1.0e-7:
                raise ArithmeticError("Photon balance failed")
            self.photon_error = max(self.photon_error, err)
            j[ring] = (field @ self.channels.T) * 1.0e-4
        return j

    def step(self):
        if self.nstep >= self.settings.steps:
            raise ValueError("Run already complete")
        dt = self.settings.seconds / self.settings.steps
        j = self.light_rates()
        # Exact competing first-order loss for fixed rates in this interval.
        probability = j * dt
        for group in self.groups:
            hazard = probability[..., group].sum(axis=-1)
            scale = np.divide(
                -np.expm1(-hazard), hazard, out=np.ones_like(hazard), where=hazard > 0
            )
            probability[..., group] *= scale[..., None]
            self.largest_fraction = max(self.largest_fraction, float((-np.expm1(-hazard)).max()))
        if self.largest_fraction > 0.05:
            raise ArithmeticError("Photolysis exceeds 5% per interval. Increase steps.")
        primary = ROUND(np.asarray(self.state[..., self.parents], dtype=float) * probability)
        m = len(self.photo)
        after = self.state + primary @ self.stoich[:m]
        idx = self.index["O1D"]
        # Competing collisions use the initial background density. Assume a
        # uniform source of excited atoms over dt and integrate their survival.
        bath = np.asarray(self.state[..., self.partners], dtype=float) / self.vol_cm3[..., None]
        rates = self.coeff[None, ...] * bath
        rates = np.concatenate([rates, np.full((*rates.shape[:2], 1), 1.0 / 110.0)], axis=-1)
        hazard = rates.sum(axis=-1) * dt
        old = np.asarray(self.state[..., idx], dtype=float)
        source = np.asarray(after[..., idx] - self.state[..., idx], dtype=float)
        remaining = ROUND(old * np.exp(-hazard) + source * (-np.expm1(-hazard)) / hazard)
        decays = _partition(after[..., idx] - remaining, rates)
        if primary.min() < 0 or decays.min() < 0:
            raise ArithmeticError("Negative reaction extent")
        self.state = after + decays @ self.stoich[m:]
        self.events[..., :m] += primary
        self.events[..., m:] += decays
        self.nstep += 1
        self.snapshot()

    def run(self):
        start = perf_counter()
        while self.nstep < self.settings.steps:
            self.step()
        self.elapsed_s = perf_counter() - start
        if not np.array_equal(self.initial + self.events @ self.stoich, self.state):
            raise ArithmeticError("Event replay mismatch")
        return self

    def report(self):
        if self.nstep != self.settings.steps:
            raise ValueError("Incomplete run")
        counts = self.events.sum(axis=(0, 1))
        nprimary = int(counts[: len(self.photo)].sum())
        photons = self.incident * self.settings.seconds
        if nprimary > photons * (1 + 1.0e-8):
            raise ArithmeticError("More dissociations than incident photons")
        return dict(
            model="Origins atmospheric populations v1",
            scope="Clear-sky primary photolysis and O(1D) losses. No gas transport, lightning or bulk reaction network.",
            backend="NumPy" if self.threads == 0 else "C++",
            threads=self.threads,
            settings=asdict(self.settings),
            surface_bar=self.pressure_bar,
            column_scale=self.scale,
            unscaled_atoms=self.raw_atoms,
            atom_target=self.target,
            cells=len(self.z) * len(self.mu),
            layers=len(self.z),
            dz_m=DZ_M,
            species=self.species,
            angle_mu=self.mu.tolist(),
            area_fractions=self.fraction.tolist(),
            initial=species_totals(self.initial, self.species),
            final=species_totals(self.state, self.species),
            initial_atoms=elemental(species_totals(self.initial, self.species)),
            final_atoms=elemental(species_totals(self.state, self.species)),
            channels={key: int(n) for key, n in zip(self.equations, counts)},
            primary_dissociations=nprimary,
            incident_photons=photons,
            wavelength_bins=self.bins,
            max_relative_photon_residual=self.photon_error,
            max_interval_loss_fraction=self.largest_fraction,
            checks_per_cell=len(self.history),
            elapsed_s=self.elapsed_s,
        )

    def rows(self):
        for i, mu in enumerate(self.mu):
            for k, z in enumerate(self.z):
                info = dict(ring=i, layer=k, mu=mu, area_m2=self.areas[i], km=z, T_K=self.T[k])
                yield info, self.initial[i, k], self.state[i, k], self.events[i, k]

    def save(self, folder):
        report = self.report()
        folder.mkdir(parents=True, exist_ok=False)
        with (folder / "history.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.history)
        with (folder / "cells.csv").open("w") as f, (folder / "events.csv").open("w") as g:
            cell = csv.writer(f, lineterminator="\n")
            ledger = csv.writer(g, lineterminator="\n")
            cell.writerow(
                ["ring", "layer", "mu", "area_m2", "km", "T_K", "bar", "frame", *self.species]
            )
            ledger.writerow(["ring", "layer", *self.equations])
            for info, first, last, n in self.rows():
                for label, pop in (("initial", first), ("final", last)):
                    bar = (
                        float(sum(pop)) * Boltzmann * info["T_K"] / (info["area_m2"] * DZ_M * 1.0e5)
                    )
                    cell.writerow([*info.values(), bar, label, *pop])
                ledger.writerow([info["ring"], info["layer"], *n])
        report["sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.csv"))
        }
        (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
