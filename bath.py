"""Periodic, microcanonical gas around the two archived incident states."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann

from encounters import MODES, fingerprint, fragment
from long_time import digest, write
from native.metal import CONV, KB, MASS, Engine
from native.run import MINIMUM
from native.scatter import load

GAS = Path("evidence/long/parcel/summary.json")
SOURCE = Path("evidence/encounters")
KEYS = ("hydrogen", "methyl")
TRACKS = ("h-singlet", "direct-singlet")
R = 5.2


def prepare(n=256, molecules=8, seed=9201):
    """Independently sample the gas in the COM frame of the unchanged incoming pair."""
    if not (1 <= n <= 8192 and 1 <= molecules <= 18):
        raise ValueError("Use 1–8192 replicas and 1–18 background molecules")
    gas = json.loads(GAS.read_text())
    t = gas["temperature_K"]
    density = gas["pressure_bar"] * 1.0e5 / (Boltzmann * t) * 1.0e-30
    side = (molecules / density) ** (1 / 3)
    names = ["N2", "CO2", "H2O", "CH4"]
    probability = np.array([gas["mole_fractions"][s] for s in names])
    omitted = 1.0 - float(probability.sum())
    probability /= probability.sum()
    states = []
    sources = {}
    starts = []
    for channel, (key, name) in enumerate(zip(KEYS, TRACKS)):
        meta, data = load(SOURCE / "incoming", key)
        folder = SOURCE / "quantum" / name
        archived = json.loads((folder / "summary.json").read_text())
        idx = archived["trial"]
        codes, x, v = data["sp"], data["x"][idx], data["v"][idx]
        with np.load(folder / "trajectory.npz") as p:
            if (
                archived["source"] != meta
                or meta["temperature_K"] != t
                or not np.array_equal(p["x"][0], x)
                or not np.array_equal(p["v"][0], v)
            ):
                raise ValueError("Initial state does not match quantum trajectory")
        sources[key] = {"trial": idx, "sha256": meta["state_sha256"], "symbols": meta["species"]}
        starts.append((codes, x, v))
    # Keep the two empty controls in the same GPU batch as the gas.
    for j in range(-2, 2 * n):
        c = j % 2
        codes, x, v = starts[c]
        size = len(codes)
        mol = np.full(size, -1, dtype=int)
        rejected = 0
        tags = []
        if j >= 0:
            rng = np.random.default_rng(np.random.SeedSequence([seed, j]))
            tags = rng.choice(len(names), molecules, p=probability).tolist()
            gas_stream = rng.normal(size=3) * np.sqrt(KB * t * CONV / MASS[codes].sum())
            for uid, kind in enumerate(tags):
                sp, q, u = fragment(names[kind], rng, 1, t)
                for _ in range(500):
                    a = q[0] + rng.uniform(-0.5 * side, 0.5 * side, 3)
                    d = a[:, None] - x
                    d -= side * np.rint(d / side)
                    if np.min(np.sum(d * d, axis=-1)) >= 2.7**2:
                        break
                    rejected += 1
                else:
                    raise ValueError("Could not place a gas molecule")
                vel = (
                    u[0] + rng.normal(size=3) * np.sqrt(KB * t * CONV / MASS[sp].sum()) - gas_stream
                )
                codes = np.r_[codes, sp]
                mol = np.r_[mol, np.full(len(sp), uid)]
                x = np.vstack([x, a])
                v = np.vstack([v, vel])
        states.append((j, c, size, codes, mol, x, v, tags, rejected))
    meta = {
        "seed": seed,
        "replicas": n,
        "gas_molecules": molecules,
        "temperature_K": t,
        "pressure_bar": gas["pressure_bar"],
        "density_A3": density,
        "side_A": side,
        "species": names,
        "probabilities": probability.tolist(),
        "omitted_fraction": omitted,
        "gas_sha256": digest(GAS),
        "modes_sha256": digest(MODES),
        "sources": sources,
        "numpy": np.__version__,
    }
    return meta, states


def flatten(states):
    sizes = np.array([len(r[3]) for r in states])
    group = np.repeat(np.arange(len(sizes)), sizes)
    return dict(
        ids=np.array([r[0] for r in states]),
        channel=np.array([r[1] for r in states]),
        size=np.array([r[2] for r in states]),
        offset=np.r_[0, np.cumsum(sizes)],
        group=group,
        rejected=np.array([r[8] for r in states]),
        tags=np.array([r[7] for r in states[2:]], dtype=int),
        **{
            k: np.concatenate([r[i] for r in states])
            for i, k in enumerate(("sp", "mol", "x", "v"), 3)
        },
    )


def layout(state):
    order = np.argsort(state["sp"], kind="stable")
    sp = state["sp"][order]
    group = state["group"][order]
    tags = state["mol"][order] < 0
    return order, sp, group, tags


def run(
    weights,
    out,
    n=256,
    molecules=8,
    seed=9201,
    duration=2000.0,
    dt=0.2,
    subset=None,
    cache=True,
    save_stride=0,
    reuse=False,
):
    steps = round(duration / dt)
    if not (0 < dt <= 0.2 and steps > 0 and np.isclose(steps * dt, duration, rtol=0, atol=1e-8)):
        raise ValueError("Invalid time grid")
    meta, states = prepare(n, molecules, seed)
    if subset is not None:
        ids = set(subset)
        if not ids <= set(range(2 * n)):
            raise ValueError("Unknown replica")
        states = [s for s in states if s[0] < 0 or s[0] in ids]
    state = flatten(states)
    if np.any(np.diff(state["offset"]) > 64):
        raise ValueError("One sampled cell exceeds the 64-atom Metal group limit")
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "start.npz", **state)
    order, sp, g, tag = layout(state)
    inverse = np.argsort(order)
    x, v = state["x"][order], state["v"][order]
    mass = MASS[sp, None]
    half = 0.5 * dt * CONV / mass
    cells = len(states)
    starts = inverse[state["offset"][:-1]]
    partners = inverse[state["offset"][:-1] + 4]
    system_mass = np.bincount(g[tag], weights=mass[tag, 0])
    edge = meta["side_A"]
    closest = np.full(cells, R)
    snapshot = x.copy()
    snapv = v.copy()
    which = np.full((cells, 3), -1, dtype=int)
    first = np.full(cells, -1, dtype=int)
    last = first.copy()
    touched = np.zeros(cells, dtype=int)
    minimum = np.full(cells, np.inf)
    drift = np.zeros(cells)
    spread = np.zeros(cells)
    entering = np.full(cells, -1, dtype=int)
    longest = np.zeros(cells, dtype=int)
    entries = np.zeros(cells, dtype=int)
    covalent = np.where(state["channel"] == 0, 1.07, 1.52)
    # The per-atom energy decomposition is only used after all target–gas
    # neighbours leave the finite cutoff. Never assign interaction energy.
    times = []
    history = []
    snapshots = []
    start = time.perf_counter()
    force = None
    with Engine(weights, sp, edge, compress=True, memo=cache) as gpu:
        gpu.split_trials(g, periodic_tags=tag, reuse=reuse)
        if reuse:
            meta["reuse"] = True
        meta.update(
            device=gpu.device,
            weights_sha256=gpu.sha,
            models=gpu.m,
            atoms=len(sp),
            steps=steps,
            dt_fs=dt,
            cache=cache,
            duration_fs=dt * steps,
            input_sha256=fingerprint(state),
        )
        print(out, meta["atoms"], "atoms", cells, "cells", edge, "A", flush=True)
        for k in range(steps + 1):
            if k:
                v += half * force
                x += dt * v
            _, f, pairs = gpu.evaluate(x)
            if np.any(pairs["r"] < MINIMUM[sp[pairs["i"]], sp[pairs["j"]]]):
                bad = np.flatnonzero(pairs["r"] < MINIMUM[sp[pairs["i"]], sp[pairs["j"]]])[0]
                raise ArithmeticError(
                    f"Short-distance guard at step {k}, cell {g[pairs['i'][bad]]}"
                )
            force = f.mean(axis=0)
            if k:
                v += half * force
            vv = np.einsum("ij,ij->i", v, v) * mass[:, 0] / (2 * CONV)
            energy = gpu.trial_energy.mean(axis=0) + np.bincount(g, weights=vv)
            if k == 0:
                baseline = energy.copy()
                first_core = gpu.tagged_energy.copy()
            np.maximum(drift, abs(energy - baseline), out=drift)
            near = gpu.nearest["r"]
            contacts = near < R
            if np.any(contacts):
                first[contacts & (first < 0)] = k
                last[contacts] = k
                touched += contacts
                better = near < closest
                if np.any(better):
                    closest[better] = near[better]
                    changed = better[g]
                    snapshot[changed] = x[changed]
                    snapv[changed] = v[changed]
                    which[better, 0] = k
                    which[better, 1] = order[gpu.nearest["i"][better]]
                    which[better, 2] = order[gpu.nearest["j"][better]]
            delta = x[starts] - x[partners]
            delta -= edge * np.rint(delta / edge)
            r = np.linalg.norm(delta, axis=1)
            np.minimum(minimum, r, out=minimum)
            new = (entering < 0) & (r <= 1.2 * covalent)
            entries += new
            entering[new] = k
            entering[r > 1.35 * covalent] = -1
            np.maximum(longest, np.where(entering >= 0, k - entering, 0), out=longest)
            dev = f[:, tag] - force[tag]
            rms = np.sqrt(np.einsum("kij,kij->i", dev, dev) / len(f))
            np.maximum.at(spread, g[tag], rms)
            if k % round(2 / dt) == 0 or k == steps:
                times.append(k)
                moment = np.column_stack(
                    [np.bincount(g[tag], weights=q) for q in (mass[tag] * v[tag]).T]
                )
                translation = np.sum(moment**2, axis=1) / (2 * CONV * system_mass)
                kinetic = np.bincount(g[tag], weights=vv[tag])
                internal = gpu.tagged_energy.mean(axis=0) + kinetic - translation
                internal[contacts] = np.nan
                history.append(
                    np.stack([r, near, internal, translation, energy - baseline], axis=1)
                )
            if save_stride and (k % save_stride == 0 or k == steps):
                snapshots.append(x[inverse])
            if k % 1000 == 0 or k == steps:
                print(
                    k,
                    round(time.perf_counter() - start, 2),
                    int(sum(first >= 0)),
                    int(sum(closest < 3.0)),
                    max(drift),
                    flush=True,
                )
        data = {
            "final_x": x[inverse],
            "final_v": v[inverse],
            "first": first,
            "last": last,
            "frames_in_range": touched,
            "closest_A": closest,
            "where": which,
            "closest_x": snapshot[inverse],
            "closest_v": snapv[inverse],
            "peak_drift_eV": drift,
            "peak_spread_eV_A": spread,
            "min_target_A": minimum,
            "entries": entries,
            "longest_fs": longest * dt,
            "initial_energy_eV": baseline,
            "final_energy_eV": energy,
            "initial_core": first_core,
            "final_core": gpu.tagged_energy.copy(),
        }
        meta["elapsed_s"] = time.perf_counter() - start
    if save_stride:
        np.savez_compressed(out / "frames.npz", x=np.asarray(snapshots), stride=save_stride)
    np.savez_compressed(out / "end.npz", **data)
    np.savez_compressed(out / "history.npz", steps=np.asarray(times), series=np.asarray(history))
    meta.update(
        output_sha256=fingerprint(data),
        history_sha256=digest(out / "history.npz"),
        fields=[
            "target_A",
            "nearest_capped_5.2_A",
            "internal_if_detached_eV",
            "translation_eV",
            "total_drift_eV",
        ],
    )
    write(out / "summary.json", meta)
    return meta, data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--molecules", type=int, default=8)
    p.add_argument("--seed", type=int, default=9201)
    p.add_argument("--fs", type=float, default=2000.0)
    p.add_argument("--dt", type=float, choices=(0.2, 0.1, 0.05), default=0.2)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument(
        "--reuse", action="store_true", help="Reuse exact, disconnected copies and Verlet lists"
    )
    p.add_argument(
        "--replay",
        type=Path,
        help="Repeat every initially or subsequently exposed cell plus two controls",
    )
    p.add_argument("--save-stride", type=int, default=0)
    a = p.parse_args()
    ids = None
    if a.replay:
        with np.load(a.replay / "end.npz") as f, np.load(a.replay / "start.npz") as original:
            ids = original["ids"][f["first"] >= 0].tolist()
        prev = json.loads((a.replay / "summary.json").read_text())
        if (a.n, a.molecules, a.seed, a.fs) != (
            prev["replicas"],
            prev["gas_molecules"],
            prev["seed"],
            prev["duration_fs"],
        ):
            raise ValueError("Mismatched replay conditions")
    run(
        a.weights,
        a.out,
        a.n,
        a.molecules,
        a.seed,
        a.fs,
        a.dt,
        ids,
        not a.no_cache,
        a.save_stride,
        a.reuse,
    )
