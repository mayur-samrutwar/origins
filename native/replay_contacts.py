"""Recover the actual close approaches from the archived periodic gas trajectory."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from metal import MASS, CONV, Engine
from run import fingerprint


def inventory(folder):
    cfg = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "initial.npz", allow_pickle=False) as p:
        sp, ids, names, x, v = (p[k] for k in ("species", "molecule", "names", "x", "v"))
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as p:
        history = json.loads(str(p["record"]))
        if fingerprint(sp, ids, p["x"], p["v"]) != cfg["final_sha256"]:
            raise ValueError("Checkpoint and summary differ")
    if fingerprint(sp, ids, x, v) != cfg["initial_sha256"]:
        raise ValueError("Changed initial state")
    pairs = history["monitor"]["encounters"]
    if len(pairs) != cfg["distinct_molecule_pairs_under_2p5_A"]:
        raise ValueError("Encounter list differs")
    atoms = np.flatnonzero(np.isin(ids, np.ravel(pairs)))
    return cfg, sp, ids, names, x, v, pairs, atoms


def replay(weights, folder, out):
    cfg, sp, ids, _, x, v, pairs, atoms = inventory(folder)
    dt = cfg["dt_fs"]
    half = 0.5 * dt * CONV / MASS[sp, None]
    frames = cfg["steps"] + 1
    coords = np.empty((frames, len(atoms), 3))
    seen = set()
    force = None
    with Engine(
        weights,
        sp,
        cfg["box_A"],
        compress=cfg["dimer_compression"],
        memo=cfg["nitrogen_cache"],
        tile=cfg["tile_rows"],
    ) as engine:
        if engine.sha != cfg["weights_sha256"] or engine.device != cfg["device"]:
            raise ValueError("Different model or device")
        start = time.perf_counter()
        for k in range(frames):
            if k:
                v += half * force
                x += dt * v
            _, forces, contacts = engine.evaluate(x, always=cfg["always_rebuild"])
            force = forces.mean(axis=0)
            if k:
                v += half * force
            a, b = ids[contacts["i"]], ids[contacts["j"]]
            cross = a != b
            for i, j in zip(a[cross], b[cross]):
                seen.add(tuple(sorted((int(i), int(j)))))
            coords[k] = x[atoms]
            if k % 250 == 0:
                print(k, round(time.perf_counter() - start, 2), len(seen), flush=True)
    if (
        sorted(seen) != sorted(map(tuple, pairs))
        or fingerprint(sp, ids, x, v) != cfg["final_sha256"]
    ):
        raise ValueError("Replay failed to reproduce the endpoint or the set of encounters")
    np.savez_compressed(
        out, atoms=atoms, x=coords, initial=cfg["initial_sha256"], final=cfg["final_sha256"]
    )


def extracted(folder, trace):
    """Minimum-image distances at every step, retaining whole contiguous molecules."""
    from metal import HCNO

    cfg, sp, ids, names, x, _, pairs, atoms = inventory(folder)
    with np.load(trace, allow_pickle=False) as p:
        coords = p["x"]
        if (
            not np.array_equal(p["atoms"], atoms)
            or str(p["initial"]) != cfg["initial_sha256"]
            or str(p["final"]) != cfg["final_sha256"]
            or not np.array_equal(coords[0], x[atoms])
            or len(coords) != cfg["steps"] + 1
            or not np.isfinite(coords).all()
        ):
            raise ValueError("Different periodic replay")
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as p:
        if not np.array_equal(coords[-1], p["x"][atoms]):
            raise ValueError("Different endpoint")
    for a, b in pairs:
        left, right = [np.flatnonzero(ids[atoms] == m) for m in (a, b)]
        sel = np.r_[left, right]
        n = len(left)
        points = coords[:, sel, :].copy()
        box = cfg["box_A"]
        points -= box * np.rint((points - points[:, 0:1]) / box)
        # Rigid translation only. Save positions relative to one nucleus.
        points -= points[:, 0:1].copy()
        r = np.linalg.norm(points[:, :n, None] - points[:, None, n:], axis=3)
        k, i, j = map(int, np.unravel_index(r.argmin(), r.shape))
        if not r[k, i, j] < 2.5 or np.ptp(points, axis=1).max() >= box / 2:
            raise ValueError("Ambiguous image or missing approach")
        yield (
            dict(
                molecules=[a, b],
                reactants=[str(names[a]), str(names[b])],
                atom_ids=atoms[sel].tolist(),
                species="".join(HCNO[c] for c in sp[atoms[sel]]),
                first_size=n,
                atoms=[i, j + n],
                minimum_A=float(r[k, i, j]),
                step=k,
                time_fs=k * cfg["dt_fs"],
                dt_fs=cfg["dt_fs"],
            ),
            points,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "folder", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    replay(args.weights, args.folder, args.out)
