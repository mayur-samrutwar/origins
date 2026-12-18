"""Independent pools of deformed methyl encounter geometries for Stage 4."""

import argparse
import json
from pathlib import Path

import numpy as np

from flex_dynamics import TEMPS, Engine, coefficients, digest, launch, run
from flex_structure import ROOT as OLD
from flex_structure import read

ROOT = Path("evidence/forces")
SEEDS = {"train": 165720, "test": 728250}
COUNTS = {"train": 4, "test": 2}
FAMILIES = ("tilt", "umbrella", "lateral", "stretch")
STEP = 0.004
DT = 0.125


def pool(out):
    for label, base in SEEDS.items():
        for t in TEMPS:
            run(out / "pool" / label, "metal", 1024, base + t, DT, ["large_flex"], [t], 1024, True)


def select(y, count):
    # Use disjoint trajectories, with a single geometry from each. All
    # stratification is for the electronic data, never for rate estimates.
    passes = np.flatnonzero(y[:, 2] == 2)
    if len(passes) < 3 * count:
        raise ValueError("Insufficient crossings")
    for s, r in enumerate((2.66, 3.12, 3.65)):
        for j, i in enumerate(passes[s * count : (s + 1) * count]):
            yield s, j, int(i), r
    for s, (a, b) in enumerate(((2.90, 3.60), (3.60, 4.20), (4.20, 5.50)), start=3):
        ids = np.flatnonzero((y[:, 2] == 1) & (y[:, 0] >= a) & (y[:, 0] < b))
        if len(ids) < count:
            raise ValueError("Insufficient returns")
        for j, i in enumerate(ids[:count]):
            yield s, j, int(i), None


def unit(v):
    return v / np.linalg.norm(v)


def directions(x, kind):
    # Displacements have units of angstroms per unit of the chosen coordinate.
    # Translate B rigidly for the radial and lateral projections.
    axis = unit(x[4] - x[0])
    radial = np.zeros_like(x)
    radial[4:] = axis
    second = np.zeros_like(x)
    b = x[5:] - x[4]
    normal = unit(np.cross(b[1] - b[0], b[2] - b[0]))
    if kind == "tilt":
        turn = unit(b[0] - b[1])
        v = np.cross(turn, b)
        second[5:] = v / np.linalg.norm(v)
    elif kind == "umbrella":
        second[5:] = normal
    elif kind == "stretch":
        second[5] = unit(b[0])
    elif kind == "lateral":
        second[4:] = unit(np.cross(axis, normal))
    else:
        raise KeyError(kind)
    return radial, second


def generate(base, role):
    engine = Engine()
    p = coefficients(read(OLD / "potential.json"), "large_flex", DT)
    for k, t in enumerate(TEMPS):
        seed = SEEDS[role] + t
        x = launch(t, 1024, seed)[0]["flex"]
        with np.load(base / "pool" / role / f"{t}-large_flex.npz", allow_pickle=False) as data:
            y = data["values"]
            meta = json.loads(str(data["meta"]))
        if meta["inputs_sha256"] != digest(x) or meta["step_fs"] != DT or meta["seed"] != seed:
            raise ValueError("Pool mismatch")
        for s, j, i, target in select(y, COUNTS[role]):
            trace, ref = engine.trace(x[i], p, stride=1)
            if ref[2] != y[i, 2]:
                raise ArithmeticError(f"Status mismatch {i}")
            cc = np.linalg.norm(trace[:, 4] - trace[:, 0], axis=1)
            index = int(cc.argmin() if target is None else np.flatnonzero(cc <= target)[0])
            kind = FAMILIES[(s + j + k) % 4]
            xyz = trace[index]
            u, v = directions(xyz, kind)
            yield {
                "id": f"{role}-{t}-{s}-{j}",
                "role": role,
                "T_K": t,
                "seed": seed,
                "index": i,
                "stratum": s,
                "step": index,
                "status": int(ref[2]),
                "cc_A": cc[index],
                "kind": kind,
                "xyz_A": xyz.tolist(),
                "radial": u.tolist(),
                "other": v.tolist(),
            }


def write(rows, out):
    with out.open("x") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pool", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.pool:
        pool(a.out)
    else:
        for role in SEEDS:
            rows = list(generate(a.source, role))
            write(rows, a.out / (role + "_geometry.jsonl"))
            print(role, len(rows))
