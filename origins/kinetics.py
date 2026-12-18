"""Isothermal, constant-volume gas network for finite populations.

The reduced model is a well-mixed master equation. It contains known channels
only. Chemical and photon clocks do not change the atomistic force field.
"""

import math
from collections import Counter
from functools import lru_cache

import h5py
import numpy as np
from ruamel.yaml import YAML
from scipy.constants import Boltzmann, R

from .planet import MECHANISM, Atmosphere
from .solar import INPUT, MD, spectral, transport
from .weak_absorption import mean_intensity, repair


@lru_cache(None)
def source():
    data = YAML(typ="safe").load(MECHANISM)
    species = {s["name"]: s for s in data["species"] if set(s["composition"]) <= set("CHNOS")}
    return species, data["reactions"]


def coefficients(species, T):
    th = species["thermo"]
    edges = th["temperature-ranges"]
    if th["model"] != "Shomate" or not edges[0] <= T <= edges[-1]:
        raise ValueError("Temperature outside thermodynamic data for " + species["name"])
    idx = sum(T >= edge for edge in edges[1:-1])
    return th["data"][idx]


def chemical_potential(species, T):
    """Dimensionless standard Gibbs energy at one bar. Shomate H in kJ/mol."""
    a, b, c, d, e, f, g = coefficients(species, T)
    t = T / 1000.0
    h = a * t + b * t**2 / 2 + c * t**3 / 3 + d * t**4 / 4 - e / t + f
    s = a * math.log(t) + b * t + c * t**2 / 2 + d * t**3 / 3 - e / (2 * t * t) + g
    return (1000.0 * h / T - s) / R


def arr(rate, T):
    return rate["A"] * T ** rate["b"] * math.exp(-rate["Ea"] / T)


def thermal(T, density):
    """Return directional coefficients in molecules, cm and seconds.
    Pressure-dependent rates use the prescribed background gas density.
    """
    species, records = source()
    g = {n: chemical_potential(s, T) for n, s in species.items()}
    standard = 1.0e5 / (Boltzmann * T * 1.0e6)
    for row in records:
        eq = row["equation"].replace(" (+ M)", "").replace(" + M", "")
        if " <=> " not in eq:
            continue
        left, right = [tuple(side.split(" + ")) for side in eq.split(" <=> ")]
        if not set(left + right) <= species.keys():
            continue
        kind = row.get("type", "elementary")
        if kind == "falloff":
            lo = arr(row["low-P-rate-constant"], T) * density
            hi = arr(row["high-P-rate-constant"], T)
            if not lo and not hi:
                continue
            k = lo / (1.0 + lo / hi)
        elif kind in ("elementary", "three-body"):
            k = arr(row["rate-constant"], T) * (density if kind == "three-body" else 1.0)
        else:
            raise ValueError("Unknown reaction type")
        if k == 0.0:
            continue
        delta = math.fsum([g[s] for s in right] + [-g[s] for s in left])
        kr = math.exp(math.log(k) + delta - (len(right) - len(left)) * math.log(standard))
        yield left, right, k, kr, kind, row


def channel_name(before, after):
    return " + ".join(before) + " => " + " + ".join(after)


@lru_cache(None)
def yields(bin_nm):
    # The same quantum-yield normalization, zero exterior cross sections,
    # and photodissociation <= photoabsorption convention as origins.solar.
    _, wave, *_ = spectral(bin_nm)
    rates = {}
    for path in sorted((INPUT / "photo").rglob("*.h5")):
        with h5py.File(path) as f:
            w = f["wavelengths"][:].astype(float)
            q = f["photodissociation-qy"]
            y = {s: np.interp(wave, q["wavelengths"][:], q[s][:]) for s in q if s != "wavelengths"}
            ab = np.interp(wave, w, f["photoabsorption"][:], left=0.0, right=0.0)
            xs = np.interp(wave, w, f["photodissociation"][:], left=0.0, right=0.0)
            total = sum(y.values())
            if np.any((xs > 0) & (total <= 0)):
                raise ValueError("Missing quantum yield " + path.stem)
            for eq, values in y.items():
                rates[eq] = np.minimum(ab, xs) * values / np.where(total > 0, total, 1.0)
    wanted = {
        r["equation"]
        for r in source()[1]
        if " + hv " in r["equation"] and "Cl" not in r["equation"]
    }
    if set(rates) != wanted:
        raise ValueError("Unexpected photolysis channels")
    return rates


@lru_cache(None)
def local(settings, ring, layer):
    """Layer-mean flux from the initial profile, held fixed during the experiment."""
    mod = Atmosphere(settings)
    if not 0 <= layer < len(mod.T) or not 0 <= ring < len(mod.mu):
        raise ValueError("Atmospheric cell outside grid")
    T = mod.T[layer]
    counts = dict(zip(mod.species, mod.initial[ring, layer]))
    total = sum(counts.values())
    mix = {k: v / total for k, v in counts.items() if v}
    density = total / mod.vol_cm3[ring, 0]
    mu = mod.mu[ring]
    rates = yields(settings.bin_nm)
    field = np.zeros(mod.bins)
    if mu > 0.0 and settings.sun > 0.0:
        cols = np.asarray(mod.initial[ring, :, : len(mod.sigma)], dtype=float) / (
            mod.areas[ring] * 1.0e4
        )
        ab, ray = cols @ mod.sigma, cols @ mod.ray
        p = transport(ab, ray, mu, settings.albedo)
        repair(p, ab, ray, mu)
        a, r = ab[layer], ray[layer]
        np.divide(p["lost"][layer], a, out=field, where=a > 0.0)
        # A transparent wavelength may still photolyze a trace product.
        u = p["down"] + p["up"]
        endpoints = u[layer] + u[layer + 1]
        transparent = (a == 0.0) & (r > 0.0)
        if np.any(transparent):
            m = transparent
            field[m] = mean_intensity(a[m], r[m], mu, p["direct"][layer + 1, m], endpoints[m])
        vacuum = (a + r) == 0.0
        field[vacuum] = p["direct"][layer, vacuum] / mu + u[layer, vacuum] / MD
        field *= mu * mod.photons * 1.0e-4
    if np.any(field < 0.0) or not np.isfinite(field).all():
        raise ArithmeticError("Invalid photon flux")
    j = {name: float(xs @ field) for name, xs in rates.items()}
    return dict(
        temperature_K=float(T),
        density_cm3=float(density),
        pressure_bar=float(density * Boltzmann * T * 10.0),
        altitude_km=float(mod.z[layer]),
        ring=ring,
        layer=layer,
        mu=float(mu),
        mix=mix,
        light=j,
        profile=settings.profile,
        bin_nm=settings.bin_nm,
        sun=settings.sun,
        atoms_global=mod.target,
    )


class Network:
    """Mass action hazards for a discrete, well-mixed population."""

    def __init__(self, env):
        species, _ = source()
        self.labels = list(species)
        self.env = env
        self.elements = sorted(set().union(*(s["composition"] for s in species.values())))
        self.formula = np.array(
            [[s["composition"].get(e, 0) for e in self.elements] for s in species.values()],
            dtype=np.int64,
        )
        self.ids = {s: i for i, s in enumerate(self.labels)}
        self.eqs = []
        self.k = []
        self.react = []
        self.prod = []
        self.family = []
        for a, b, k, kr, kind, _ in thermal(env["temperature_K"], env["density_cm3"]):
            self.add(a, b, k, kind)
            self.add(b, a, kr, kind)
        self.thermal_count = len(self.k)
        self.add(("O1D",), ("O",), 1.0 / 110.0, "radiative")
        for eq, k in sorted(env["light"].items()):
            a, b = eq.split(" + hv => ")
            self.add((a,), tuple(b.split(" + ")), k, "photon")
        self.k = np.array(self.k)
        self.net = np.array(self.prod) - np.array(self.react)
        self.react = np.array(self.react)
        if np.any(self.net @ self.formula) or np.any(self.k < 0.0) or not np.isfinite(self.k).all():
            raise ArithmeticError("Invalid reaction mechanism")
        if np.max(self.react.sum(1)) > 3:
            raise ValueError("Unsupported molecularity")
        self.light = np.array(self.family) == "photon"
        self.indices = np.full((3, len(self.k)), -1, dtype=int)
        self.previous = np.zeros_like(self.indices)
        for j, row in enumerate(self.react):
            parts = np.repeat(np.arange(len(row)), row)
            for i, p in enumerate(parts):
                self.indices[i, j] = p
                self.previous[i, j] = np.sum(parts[:i] == p)
        self.order = self.react.sum(1)

    def add(self, a, b, k, kind):
        def row(items):
            c = Counter(items)
            return [c[s] for s in self.labels]

        if not set(a + b) <= self.ids.keys():
            raise ValueError("Unknown compound")
        self.react.append(row(a))
        self.prod.append(row(b))
        self.eqs.append(channel_name(a + (("hv",) if kind == "photon" else ()), b))
        self.k.append(k)
        self.family.append(kind)

    def populations(self, counts):
        if not set(counts) <= self.ids.keys() or not all(
            type(v) is int and v >= 0 for v in counts.values()
        ):
            raise ValueError("Unknown or invalid gas population")
        if not 1 <= sum(counts.values()) <= 10**15:
            raise ValueError("Use 1 to 10^15 particles")
        return np.array([counts.get(s, 0) for s in self.labels], dtype=np.int64)

    def unpack(self, pop):
        return {s: int(n) for s, n in zip(self.labels, pop) if n}

    def propensity(self, n, vol):
        """Rates in events per second. Repeated reactants have n(n-1) ordered pairs."""
        ext = np.append(n, 1)
        p = self.k / vol ** (self.order - 1)
        for ix, sub in zip(self.indices, self.previous):
            p *= np.maximum(0, ext[ix] - sub)
        return p

    def initialize(self, side_um, seed):
        if not math.isfinite(side_um) or not 0.001 <= side_um <= 1000.0:
            raise ValueError("Invalid cube width")
        volume = (side_um * 1.0e-4) ** 3
        particles = round(self.env["density_cm3"] * volume)
        if not 1 <= particles <= 10**15:
            raise ValueError("Sample outside particle count range")
        # Put the most abundant gas last so floating point subtraction is
        # never used to calculate the probability of a rare species.
        mix = self.env["mix"]
        labels = sorted(mix, key=mix.get)
        draws = np.random.default_rng(seed).multinomial(particles, [mix[s] for s in labels])
        counts = {s: int(v) for s, v in zip(labels, draws) if v}
        return counts, volume

    def configure(self, counts, volume, light=True):
        n = self.populations(counts)
        if (
            not 0.0 < volume < math.inf
            or abs(n.sum() / volume / self.env["density_cm3"] - 1.0) > 1.0e-4
        ):
            raise ValueError("Inconsistent sample volume or density")
        scale = self.k / volume ** (self.order - 1)
        if not light:
            scale[self.light] = 0.0
        if not np.isfinite(scale).all():
            raise ValueError("Invalid propensities")
        return n, scale

    def integrate(self, counts, volume, seconds, seed, light=True, native=False, limit=2000000):
        from .jump import simulate

        n, scale = self.configure(counts, volume, light)
        initial = n.copy()
        waits, ids = simulate(
            n, scale, self.indices, self.previous, self.net, seconds, seed, native, limit
        )
        totals = np.bincount(ids, minlength=len(self.eqs))
        if (
            n.min() < 0
            or not np.array_equal(n, initial + totals @ self.net)
            or not np.array_equal(n @ self.formula, initial @ self.formula)
        ):
            raise ArithmeticError("Population or elemental balance mismatch")
        # An externally fixed gas density sets the collision bath for falloff rates.
        # Bound the maximum fractional change in total population along the path.
        change = self.net.sum(1)[ids].cumsum()
        drift = float(abs(change).max(initial=0) / initial.sum())
        if drift > 1.0e-4:
            raise ArithmeticError("Bath density changed appreciably")
        result = dict(
            seed=seed,
            seconds=seconds,
            volume_cm3=volume,
            light=light,
            molecules_initial=int(initial.sum()),
            atoms=int((initial @ self.formula).sum()),
            initial_elements=dict(zip(self.elements, map(int, initial @ self.formula))),
            final_elements=dict(zip(self.elements, map(int, n @ self.formula))),
            initial=self.unpack(initial),
            final=self.unpack(n),
            event_count=len(ids),
            direct_photolysis=int(totals[self.light].sum()),
            max_particle_drift_fraction=drift,
            initial_total_propensity_s_1=float(
                (self.propensity(initial, volume) * (light | ~self.light)).sum()
            ),
            counts={self.eqs[i]: int(v) for i, v in enumerate(totals) if v},
        )
        return result, waits, ids
