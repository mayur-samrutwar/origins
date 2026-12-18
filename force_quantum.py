"""Projected counterpoise-corrected quantum forces on actual methyl collisions."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from flex_electronic import calculate, interaction, job
from flex_fit import from_lines
from flex_structure import ROOT as OLD
from flex_structure import read
from force_samples import ROOT, STEP, write


def subset(kind):
    if kind == "fine":
        # Repeat one training trajectory per temperature and stratum at h/2.
        return [p for p in from_lines(ROOT / "train_geometry.jsonl") if p["id"].endswith("-0")]
    if kind not in ("train", "test"):
        raise ValueError(kind)
    return from_lines(ROOT / (kind + "_geometry.jsonl"))


def jobs(row, fine):
    x = np.asarray(row["xyz_A"])
    step = STEP / 2 if fine else STEP
    name = row["id"]
    yield job(name + "-center", row["role"], x)
    for axis in ("radial", "other"):
        for sign in (-1, 1):
            suffix = "fine" if fine else "base"
            yield job(
                f"{name}-{axis}-{suffix}-{sign:+d}",
                row["role"],
                x + sign * step * np.asarray(row[axis]),
            )


def execute(raw, kind, workers):
    raw.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(calculate, raw, p, incore=True): p["id"]
            for row in subset(kind)
            for p in jobs(row, kind == "fine")
        }
        for i, f in enumerate(as_completed(tasks), 1):
            if f.exception():
                print("Failure", tasks[f], f.exception(), flush=True)
                failures.append(tasks[f])
            if i % 10 == 0 or i == len(tasks):
                print(kind, i, len(tasks), round(time.perf_counter() - start, 2), flush=True)
    if failures:
        raise ArithmeticError(failures)


def observables(points, step):
    # Negative derivative of interaction energy, including both ghost fragments.
    a, b, c, d, e = map(interaction, points)
    return np.array(
        [a - read(OLD / "potential.json")["far_eV"], (b - c) / (2 * step), (d - e) / (2 * step)]
    )


def pack(raw, kind, out):
    records = []
    fine = kind == "fine"
    step = STEP / 2 if fine else STEP
    for r in subset(kind):
        cases = []
        for q in jobs(r, fine):
            row = read(raw / (q["id"] + ".json"))
            if (
                any(row[k] != v for k, v in q.items())
                or abs(interaction(row) - row["interaction_eV"]) > 1.0e-10
            ):
                raise ValueError("Unexpected energy input")
            cases.append(row)
        records.append(
            {
                "id": r["id"],
                "step_A": step,
                "measurements": observables(cases, step).tolist(),
                "points": cases,
            }
        )
    write(records, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("kind", choices=["train", "test", "fine"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--pack", type=Path)
    a = p.parse_args()
    if a.pack:
        pack(a.raw, a.kind, a.pack)
    else:
        execute(a.raw, a.kind, a.workers)
