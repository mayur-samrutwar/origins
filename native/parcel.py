"""Build a finite sample of gas molecules from an archived atmosphere."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from metal import CONV, HCNO, KB, MASS

ROOT = Path(__file__).resolve().parents[1]
# Geometries in angstroms. Only initial conditions, never constraints.
WATER = np.deg2rad(104.5)
TEMPLATES = {
    "N2": ("NN", [[0, 0, 0], [1.10, 0, 0]]),
    "O2": ("OO", [[0, 0, 0], [1.21, 0, 0]]),
    "H2": ("HH", [[0, 0, 0], [0.745, 0, 0]]),
    "OH": ("OH", [[0, 0, 0], [0.97, 0, 0]]),
    "CO": ("CO", [[0, 0, 0], [1.14, 0, 0]]),
    "NO": ("NO", [[0, 0, 0], [1.15, 0, 0]]),
    "CO2": ("COO", [[0, 0, 0], [1.175, 0, 0], [-1.175, 0, 0]]),
    "H2O": ("OHH", [[0, 0, 0], [0.975, 0, 0], [0.975 * np.cos(WATER), 0.975 * np.sin(WATER), 0]]),
    "CH4": (
        "CHHHH",
        np.array([[0, 0, 0], [1, 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1]]) * 1.09 / np.sqrt(3),
    ),
    "CH3": (
        "CHHH",
        [[0, 0, 0], [1.08, 0, 0], [-0.54, 0.54 * np.sqrt(3), 0], [-0.54, -0.54 * np.sqrt(3), 0]],
    ),
    "CH2O": ("COHH", [[0, 0, 0], [1.21, 0, 0], [-0.59, 0.93, 0], [-0.59, -0.93, 0]]),
    **{s: (s, [[0, 0, 0]]) for s in HCNO},
}
AMBIENT_K = 292.95
SCENARIOS = {
    "hydrogen": ("native/inputs/hydrogen.csv", 1),
    "hydrogen-jump": ("native/inputs/hydrogen.csv", 0),
    "uv": ("native/inputs/uv.csv", 1),
    "dark": ("native/inputs/dark.csv", 1),
    "ambient": ("evidence/flash/primary.csv", 0),
    "impulse": ("evidence/flash/primary.csv", 0),
    "pulse": ("evidence/transfer/pulse2_trace.csv", 0),
    "cooling": ("evidence/flash/primary.csv", 15),
}


def cell_atmosphere(path):
    """Read one fixed altitude and solar angle without multiplying any trajectory."""
    raw = path.read_bytes()
    d = json.loads(raw)
    if d.get("format") != "origins-atmospheric-cell-1":
        raise ValueError("Use planet.py cell to export a population")
    counts = d["particles"]
    if (
        not counts
        or any(type(n) is not int or n < 0 for n in counts.values())
        or not sum(counts.values())
    ):
        raise ValueError("Invalid atmospheric population")
    temperature, pressure = float(d["temperature_K"]), float(d["pressure_bar"])
    if not (0 < temperature < 1.0e5 and 0 < pressure < 1.0e5):
        raise ValueError("Invalid cell temperature or pressure")
    total = sum(counts.values())
    p = path.resolve()
    return dict(
        scenario="atmospheric-cell",
        source=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else path.name,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_time_s=d["source_time_s"],
        temperature_K=temperature,
        pressure_bar=pressure,
        ring=d["ring"],
        layer=d["layer"],
        altitude_km=d["altitude_km"],
        mu=d["mu"],
        atoms_global=d["atoms_global"],
        mole_fractions={k: v / total for k, v in counts.items() if v},
    )


def atmosphere(scenario):
    if isinstance(scenario, Path):
        return cell_atmosphere(scenario)
    path, index = SCENARIOS[scenario]
    with (ROOT / path).open() as stream:
        row = next(itertools.islice(csv.DictReader(stream), index, index + 1))
    fractions = {k: float(v) for k, v in list(row.items())[7:] if float(v) > 0}
    temp, pressure = float(row["T_K"]), float(row["bar"])
    if scenario == "ambient":
        temp, pressure = AMBIENT_K, 1.0
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError("Input mole fractions do not sum to one")
    return dict(
        scenario=scenario,
        source=path,
        row=index,
        source_time_s=float(row["time_s"]),
        source_sha256=hashlib.sha256((ROOT / path).read_bytes()).hexdigest(),
        temperature_K=temp,
        pressure_bar=pressure,
        mole_fractions=fractions,
    )


def apportion(fractions, n):
    """Largest remainder method. No guarantee of representing even one trace molecule."""
    expected = {s: n * x for s, x in fractions.items()}
    counts = {s: int(x) for s, x in expected.items()}
    for s in sorted(counts, key=lambda k: counts[k] - expected[k])[: n - sum(counts.values())]:
        counts[s] += 1
    return {s: c for s, c in counts.items() if c}


def rotations(rng, n):
    q = rng.standard_normal((n, 4))
    a, b, c, d = (q / np.linalg.norm(q, axis=1)[:, None]).T
    return np.array(
        [
            [1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)],
        ]
    ).transpose(2, 0, 1)


def place(names, box, rng, exclusion=2.7, internal_K=None, h2_fci=False):
    """Uniform orientations and centers, rejecting only intermolecular overlaps."""
    templates = {}
    for name in set(names):
        if name not in TEMPLATES:
            raise ValueError(f"Missing geometry for sampled species {name}")
        symbols, pos = TEMPLATES[name]
        codes = [HCNO.index(c) for c in symbols]
        templates[name] = (codes, np.array(pos) - np.average(pos, axis=0, weights=MASS[codes]))
    width = exclusion + 2 * max(np.linalg.norm(q, axis=1).max() for _, q in templates.values())
    local = {}
    if internal_K is not None:
        data = json.loads((ROOT / "native/inputs/modes.json").read_text())
        for name in sorted(templates):
            codes, pos = templates[name]
            if len(codes) == 1:
                continue
            if name not in data or data[name]["elements"] != TEMPLATES[name][0]:
                raise ValueError(f"No verified harmonic geometry for {name}")
            q = data[name]
            modes = np.array(q["patterns_A_per_sqrt_eV"])
            coeff = rng.normal(size=(int((names == name).sum()), len(modes)))
            if name == "H2" and h2_fci:
                from scipy.special import ndtr

                from hydrogen import sample_radius

                table = json.loads((ROOT / "native/inputs/h2.json").read_text())
                # Match the random quantiles, including the sign of the original mode.
                sign = np.sign(modes[0, 1, 0] - modes[0, 0, 0])
                r = sample_radius(ndtr(coeff[:, 0] * sign), internal_K, table)
                shapes = np.zeros((len(r), 2, 3))
                shapes[:, 0, 0], shapes[:, 1, 0] = -0.5 * r, 0.5 * r
            else:
                shapes = np.array(q["center_A"]) + np.sqrt(KB * internal_K) * np.einsum(
                    "ni,ijk->njk", coeff, modes
                )
            width = max(width, exclusion + 2 * np.linalg.norm(shapes, axis=2).max())
            local[name] = iter(shapes)
    nc = int(box / width)
    if nc < 3:
        raise ValueError("Box too small. Increase molecule count.")
    bins, offsets = {}, list(itertools.product(range(-1, 2), repeat=3))
    species, xyz, ids, bonds = [], [], [], []
    retries = 0
    for index, (name, rot) in enumerate(zip(names, rotations(rng, len(names)))):
        codes, rel = templates[name]
        if name in local:
            rel = next(local[name])
        diff = rel @ rot
        for attempt in range(500):
            center = rng.random(3) * box
            atom = center + diff
            i, j, k = (int(x) for x in (center * (nc / box)))
            valid = True
            for u, v, w in offsets:
                for other in bins.get(((i + u) % nc, (j + v) % nc, (k + w) % nc), ()):
                    d = atom[:, None, :] - other
                    d -= box * np.rint(d / box)
                    if np.any(np.einsum("ijk,ijk->ij", d, d) < exclusion**2):
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                bins.setdefault((i, j, k), []).append(atom)
                retries += attempt
                break
        else:
            raise ValueError("Too dense to initialize this gas")
        # In the initial templates atom zero is the central atom.
        bonds.extend((len(species), len(species) + k) for k in range(1, len(codes)))
        species.extend(codes)
        ids.extend([index] * len(codes))
        xyz.extend(atom)
    order = np.argsort(species, kind="stable")
    inverse = np.argsort(order)
    start = np.sort(inverse[np.array(bonds, dtype=int).reshape(-1, 2)], axis=1)
    return np.array(species)[order], np.array(ids)[order], np.array(xyz)[order], start, retries


def prepare(scenario, n, seed, thermal=False, h2_fci=False):
    if not 2 <= n <= 500000:
        raise ValueError("Invalid gas parcel size")
    meta = atmosphere(scenario)
    counts = apportion(meta["mole_fractions"], n)
    if sum(count * len(TEMPLATES[s][0]) for s, count in counts.items() if s in TEMPLATES) > 1000000:
        raise ValueError("More than one million atoms in one gas volume")
    temp = meta["temperature_K"]
    box = (n * 1.380649e-23 * temp / (meta["pressure_bar"] * 1.0e5) * 1.0e30) ** (1 / 3)
    rng = np.random.default_rng(seed)
    names = np.repeat(list(counts), list(counts.values()))
    rng.shuffle(names)
    local = meta["scenario"] == "atmospheric-cell"
    internal = temp if local or (thermal and meta["source_time_s"] > 0) else AMBIENT_K
    if local:
        meta["unrepresented_mole_fraction"] = sum(
            f for s, f in meta["mole_fractions"].items() if s not in counts
        )
    if h2_fci:
        if not thermal or "H2" not in counts:
            raise ValueError("H2 sampling requires --thermal and at least one H2")
        meta["h2_curve_sha256"] = hashlib.sha256(
            (ROOT / "native/inputs/h2.json").read_bytes()
        ).hexdigest()
    if thermal:
        meta["modes_sha256"] = hashlib.sha256(
            (ROOT / "native/inputs/modes.json").read_bytes()
        ).hexdigest()
    sp, ids, x, bonds, retries = place(
        names, box, rng, internal_K=internal if thermal else None, h2_fci=h2_fci
    )
    mass = MASS[sp, None]
    molecular = np.bincount(ids, weights=mass[:, 0])[:, None]
    # Remove molecular translation from internal thermal velocities before
    # assigning independent Maxwell-distributed center-of-mass velocities.
    v = rng.normal(size=x.shape) * np.sqrt(KB * internal * CONV / mass)
    momentum = np.stack([np.bincount(ids, weights=p) for p in (mass * v).T], axis=1)
    translation = rng.normal(size=(n, 3)) * np.sqrt(KB * temp * CONV / molecular)
    v += (translation - momentum / molecular)[ids]
    v -= np.average(v, axis=0, weights=mass[:, 0])
    meta.update(
        seed=seed,
        molecules=n,
        counts=counts,
        atoms=len(sp),
        box_A=box,
        element_counts={e: int((sp == i).sum()) for i, e in enumerate(HCNO)},
        thermal_geometry=thermal,
        internal_velocity_K=internal,
        initial_exclusion_A=2.7,
        rejected_placements=retries,
    )
    return meta, dict(species=sp, molecule=ids, names=names, x=x, v=v, bonds=bonds)
