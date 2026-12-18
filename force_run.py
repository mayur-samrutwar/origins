"""Matched Stage 4 thermal encounter experiment. No classification or rate targets as inputs."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from flex_dynamics import COLUMNS, TEMPS, TMAX, Engine, coefficients, digest, launch
from flex_speed import dispatch
from force_fit import MODELS
from force_samples import DT, ROOT
from force_validate import frozen

SEED = 4072591
SIZE = 32768
HALF = 2048
PREFIX = 256
LONG = 24000.0
SIZES = {"main": SIZE, "half": HALF, "cpu": PREFIX}
RADII = (2.75, 2.90, 3.12, 3.65, 4.0, 5.0)


def filename(folder, kind, T, name):
    return folder / kind / f"{T}-{name}.npz"


def fingerprint():
    return hashlib.sha256((ROOT / "models.json").read_bytes()).hexdigest()


def load(folder, kind, t, name, initial=None):
    path = filename(folder, kind, t, name)
    with np.load(path, allow_pickle=False) as f:
        y = f["values"]
        ids = f["indices"]
        meta = json.loads(str(f["meta"]))
    n = SIZES.get(kind, len(ids))
    dt = DT / 2 if kind == "half" else DT
    duration = LONG if kind == "long" else TMAX
    expected = {
        "model": name,
        "kind": kind,
        "seed": SEED,
        "T_K": t,
        "n": n,
        "step_fs": dt,
        "stop_fs": duration,
        "sha256": fingerprint(),
        "columns": list(COLUMNS),
        "outputs_sha256": digest(y),
    }
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected run metadata {path}")
    if (
        ids.dtype.kind not in "iu"
        or ids.shape != (n,)
        or np.any(ids < 0)
        or np.any(ids >= SIZE)
        or len(np.unique(ids)) != n
        or (kind != "long" and not np.array_equal(ids, np.arange(n)))
    ):
        raise ValueError(f"Draw mismatch {path}")
    if initial is not None and meta["inputs_sha256"] != digest(initial[ids]):
        raise ValueError("Initial conditions do not match")
    from flex_compare import validate

    validate(y, n, int(duration / dt))
    return meta, y, ids


def group(folder, kind, t, name, learned, initial, engine, batch, workers):
    out = filename(folder, kind, t, name)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        load(folder, kind, t, name, initial)
        print("Verified cached", out, flush=True)
        return
    metal = kind in {"main", "half"}
    dt = DT / 2 if kind == "half" else DT
    duration = LONG if kind == "long" else TMAX
    if kind == "long":
        _, original, _ = load(folder, "main", t, name, initial)
        ids = np.flatnonzero(original[:, 2] == 0)
    else:
        ids = np.arange(SIZES[kind])
    x = initial[ids]
    p = coefficients(learned, "large_flex", dt, duration)
    start = time.perf_counter()
    if not len(x):
        y, kernel = np.zeros((0, len(COLUMNS))), 0.0
    elif metal:
        y, kernel = dispatch(engine, x, p, True, batch)
    elif workers > 1:
        # Each call is independent and ctypes releases the interpreter lock.
        pieces = np.array_split(x, min(workers, len(x)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(lambda section: engine.run(section, p, True)[0], pieces))
        y, kernel = np.concatenate(outputs), 0.0
    else:
        y, kernel = engine.run(x, p, True)
    elapsed = time.perf_counter() - start
    meta = {
        "model": name,
        "kind": kind,
        "seed": SEED,
        "T_K": t,
        "n": len(x),
        "step_fs": dt,
        "stop_fs": duration,
        "inputs_sha256": digest(x),
        "outputs_sha256": digest(y),
        "sha256": fingerprint(),
        "device": engine.device if metal else "CPU",
        "columns": COLUMNS,
        "wall_s": elapsed,
        "gpu_s": kernel,
        "batch": batch if metal else None,
    }
    if kind == "main":
        meta["paired_inputs"] = {
            "cpu": digest(x[:PREFIX]),
            "half": digest(x[:HALF]),
            "long": digest(x[y[:, 2] == 0]),
        }
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, meta=json.dumps(meta, allow_nan=False), values=y, indices=ids)
    tmp.replace(out)
    print(t, name, kind, meta["device"], len(y), round(elapsed, 2), flush=True)


def run(folder, kinds, temps, batch, workers):
    models = frozen()
    engine = Engine()
    for t in temps:
        x = launch(t, SIZE, SEED)[0]["flex"]
        for kind in kinds:
            for name in MODELS:
                if kind == "half" and name != "forces":
                    continue
                group(folder, kind, t, name, models[name], x, engine, batch, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--kinds", choices=["main", "half", "cpu", "long"], nargs="+", default=["main", "half"]
    )
    p.add_argument("--temperatures", type=int, nargs="+", choices=TEMPS, default=TEMPS)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    args = p.parse_args()
    run(args.out, args.kinds, args.temperatures, args.batch, args.workers)
