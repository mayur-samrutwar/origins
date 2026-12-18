"""Use time-integrated reactant availability to sample unsteered incoming pairs."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from long_time import digest, verify, write
from origins.planet import unpack

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "native"))
from metal import CONV, HCNO, KB, MASS
from parcel import TEMPLATES, rotations

# Channels are specified by incoming molecules only. No product is supplied to MD.
PAIRS = {
    "oxygen": ("CH3", "O"),
    "methyl": ("CH3", "CH3"),
    "hydrogen": ("CH3", "H"),
    "hydroxyl": ("CH4", "OH"),
}
MODES = ROOT / "native/inputs/modes.json"


def availability(folder, log, pair):
    """A randomly chosen incident flux sees an interval with weight dt times pair count."""
    left, right = pair
    a, b = (log["initial"].get(s, 0) for s in pair)
    times, states = [], []
    with gzip.open(folder / "events.csv.gz", "rt") as f:
        for event in csv.DictReader(f):
            times.append(float(event["waiting_s"]))
            states.append((a, b))
            change = unpack(event["reaction"])
            a += change.get(left, 0)
            b += change.get(right, 0)
    states.append((a, b))
    times.append(log["seconds"] - math.fsum(times))
    if min(times) < 0 or (a, b) != tuple(log["final"].get(s, 0) for s in pair):
        raise ValueError("Invalid event history")
    # Python integers for potentially large products and the identical-reactant factor.
    weights = np.array(
        [dt * (i * (i - 1) // 2 if left == right else i * j) for dt, (i, j) in zip(times, states)]
    )
    return weights, np.asarray(times), np.array(states, dtype=np.int64)


def fragment(name, rng, n, T):
    elements, pos = TEMPLATES[name]
    codes = np.array([HCNO.index(e) for e in elements])
    mass = MASS[codes]
    if len(codes) == 1:
        return codes, np.zeros((n, 1, 3)), np.zeros((n, 1, 3))
    q = json.loads(MODES.read_text())[name]
    if q["elements"] != elements:
        raise ValueError("Incorrect harmonic mode labels")
    modes = np.array(q["patterns_A_per_sqrt_eV"])
    x = np.array(q["center_A"]) + math.sqrt(KB * T) * np.einsum(
        "ni,ijk->njk", rng.normal(size=(n, len(modes))), modes
    )
    x -= np.average(x, axis=1, weights=mass)[:, None]
    v = rng.normal(size=x.shape) * np.sqrt(KB * T * CONV / mass[:, None])
    v -= np.average(v, axis=1, weights=mass)[:, None]
    return codes, x @ rotations(rng, n), v


def draw(folder, log, key, n, seed, radius=8.0):
    if not (1 <= n <= 65536 and 7.5 <= radius <= 30):
        raise ValueError("Use 1 to 65,536 trials and a sphere of 7.5–30 angstrom")
    pair = PAIRS[key]
    w, dt, states = availability(folder, log, pair)
    area = math.fsum(w)
    T = log["environment"]["temperature_K"]
    meta = dict(
        pair=pair,
        key=key,
        trials=n if area > 0 else 0,
        requested=n,
        seed=seed,
        radius_A=radius,
        temperature_K=T,
        pair_seconds=area,
        seconds=log["seconds"],
        events_sha256=log["events_sha256"],
        summary_sha256=digest(folder / "summary.json"),
        modes_sha256=digest(MODES),
        numpy=np.__version__,
    )
    if not area:
        return meta, None
    # Independent streams for time, translation and the two isolated fragments.
    streams = np.random.SeedSequence([seed, list(PAIRS).index(key)]).spawn(4)
    clock, flight, ra, rb = map(np.random.default_rng, streams)
    c = np.cumsum(w)
    idx = np.searchsorted(c, clock.random(n) * c[-1], side="right")
    if np.any(w[idx] <= 0):
        raise ValueError("Unavailable reactant pair")
    dates = np.r_[0.0, np.cumsum(dt[:-1])][idx] + dt[idx] * clock.random(n)
    ia, xa, va = fragment(pair[0], ra, n, T)
    ib, xb, vb = fragment(pair[1], rb, n, T)
    ma, mb = MASS[ia].sum(), MASS[ib].sum()
    # The speed law for crossings has an extra power of v over the volume law.
    # Thus E/kT is Gamma(2,1), and the transverse area is uniform in b^2.
    energy = flight.gamma(2.0, KB * T, n)
    speed = np.sqrt(2 * energy * CONV * (1 / ma + 1 / mb))
    b = radius * np.sqrt(flight.random(n))
    az = flight.uniform(0, 2 * np.pi, n)
    delta = np.stack([b * np.cos(az), b * np.sin(az), np.sqrt(radius**2 - b**2)], axis=-1)
    rel = np.zeros_like(delta)
    rel[:, 2] = -speed
    xa -= mb / (ma + mb) * delta[:, None, :]
    xb += ma / (ma + mb) * delta[:, None, :]
    va -= mb / (ma + mb) * rel[:, None, :]
    vb += ma / (ma + mb) * rel[:, None, :]
    x, v = np.concatenate([xa, xb], axis=1), np.concatenate([va, vb], axis=1)
    if np.min(np.linalg.norm(xa[:, :, None] - xb[:, None, :], axis=-1)) <= 5.2:
        raise ValueError("Initial fragments inside the force cutoff. Increase the sphere.")
    mean_speed = np.sqrt(8 * KB * T * CONV * (1 / ma + 1 / mb) / np.pi)
    meta.update(
        first_size=len(ia),
        species="".join(HCNO[k] for k in np.r_[ia, ib]),
        expected_gas_crossings=area * np.pi * radius**2 * mean_speed * 1e-9 / log["volume_cm3"],
    )
    return meta, dict(
        x=x,
        v=v,
        sp=np.r_[ia, ib],
        energy_eV=energy,
        impact_A=b,
        interval=idx,
        time_s=dates,
        available=states[idx],
    )


def fingerprint(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(np.ascontiguousarray(state[k]).tobytes())
    return h.hexdigest()


def generate(folder, out, n, seed, radius):
    log = verify(folder)
    out.mkdir(parents=True, exist_ok=False)
    for key in PAIRS:
        m, state = draw(folder, log, key, n, seed, radius)
        if state is not None:
            np.savez_compressed(out / (key + ".npz"), **state)
            m["state_sha256"] = fingerprint(state)
        write(out / (key + ".json"), m)
        print(key, m["trials"], m.get("expected_gas_crossings", 0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--trials", type=int, default=512)
    p.add_argument("--seed", type=int, default=420)
    p.add_argument("--radius", type=float, default=8.0)
    a = p.parse_args()
    generate(a.run, a.out, a.trials, a.seed, a.radius)
