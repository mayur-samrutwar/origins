"""Repeated, matched helium–rotor scattering with CPU or Metal."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from helium_dynamics import COLUMNS, SEED, Engine, draw

SIZE = 16384
TEMPS = (305, 515, 715)
GRAINS = (8, 24, 48)
RUNS = {"reference": (0.5, False), "half": (0.25, False), "metal": (0.5, True)}


def path(root, run, T, j):
    return root / run / f"{T}-{j}.npz"


def digest(x):
    return hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()


def batch(options):
    root, run, T, j = options
    dt, metal = RUNS[run]
    fn = path(root, run, T, j)
    if fn.exists():
        raise FileExistsError(fn)
    fn.parent.mkdir(parents=True, exist_ok=True)
    x = draw(T, j, SIZE)
    engine = Engine()
    start = time.perf_counter()
    y = engine.run(x, dt, metal)
    wall = time.perf_counter() - start
    meta = {
        "T_K": T,
        "grain": j,
        "n": SIZE,
        "dt_fs": dt,
        "backend": run,
        "device": engine.device,
        "elapsed_s": wall,
        "gpu_s": engine.seconds,
        "columns": COLUMNS,
        "seed": SEED,
        "input_sha256": digest(x),
    }
    np.savez_compressed(fn, meta=json.dumps(meta), values=y)
    print(
        T,
        j,
        run,
        engine.device,
        round(wall, 3),
        round(engine.seconds, 3),
        np.unique(y[:, -1], return_counts=True),
        flush=True,
    )


def main(folder, runs, workers):
    tasks = [(folder, run, t, j) for run in runs for t in TEMPS for j in GRAINS]
    if workers == 1:
        for task in tasks:
            batch(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(batch, tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", choices=list(RUNS), nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.out, args.run, args.workers)
