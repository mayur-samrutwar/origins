"""Matched incident trajectories for the three Stage 5 potentials."""

import argparse
import ctypes as ct
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from flex_compare import validate
from flex_dynamics import (
    COLUMNS,
    TEMPS,
    TMAX,
    Engine,
    buffer,
    coefficients,
    digest,
    launch,
)
from flex_speed import dispatch
from force_samples import DT
from force_validate import frozen
from pivot_fit import MODES, ROOT, load_model, sha

SEED = 5962107
SIZE = 16384
HALF = 2048
PREFIX = 256
LONG = 24000.0
RADIUS = 10.0
SIZES = {"main": SIZE, "half": HALF, "cpu": PREFIX}


class Pivot(Engine):
    library = "pivot"
    width = 649

    def __init__(self):
        super().__init__()
        self.surface_timer = ct.c_double()
        self.energy_count = 0
        if hasattr(self, "src"):
            self.src = b"#define PIVOT 1\n" + self.src.replace(
                b'#include "pivot.h"', Path("native/pivot.h").read_bytes()
            )
        v = buffer(np.float64)
        for fn in (self.lib.pivot_energy, self.lib.pivot_vibrations):
            fn.argtypes = [v, v, v, ct.c_uint]
            fn.restype = None

    def surface_metal(self, x, p):
        if (
            x.shape[1:] != (8, 3)
            or x.ndim != 3
            or not 0 < len(x) < 2**24
            or p.shape != (self.width,)
        ):
            raise ValueError("Invalid Metal surface sample")
        y = np.empty(len(x), dtype=np.float32)
        device = self.lib.methyl_gpu(
            self.src,
            np.ascontiguousarray(x, dtype=np.float32),
            y,
            p.astype(np.float32),
            len(x),
            2,
            ct.byref(self.surface_timer),
        )
        if not device:
            raise RuntimeError(self.lib.methyl_error().decode())
        self.device = device.decode()
        self.energy_count += len(x)
        if not np.isfinite(y).all():
            raise ArithmeticError("Invalid surface energy")
        return y.astype(float)

    def energies(self, x, p, internal=False):
        if (
            x.ndim != 3
            or x.shape[1:] != ((4, 3) if internal else (8, 3))
            or p.shape != (self.width,)
        ):
            raise ValueError("Invalid sample shape")
        fn = self.lib.pivot_vibrations if internal else self.lib.pivot_energy
        y = np.empty(len(x))
        fn(np.ascontiguousarray(x, dtype=np.float64), y, p, len(x))
        if not np.isfinite(y).all():
            raise ArithmeticError("Invalid sample energy")
        return y


def params(fitted, mode="combined", dt=DT, duration=TMAX):
    if mode not in MODES:
        raise ValueError(mode)
    base = coefficients(frozen()["forces"], "large_flex", dt, duration)
    p = np.r_[
        base,
        float(mode != "stage4"),
        fitted["basis"],
        fitted["q5"],
        fitted["c6"],
        fitted["internal"] if mode == "combined" else np.zeros(19),
    ]
    if p.shape != (Pivot.width,) or not np.isfinite(p).all():
        raise ValueError("Invalid coefficients")
    return np.ascontiguousarray(p)


def initial(engine, p, T):
    return launch(T, SIZE, SEED, radius=RADIUS, energy_fn=lambda x: engine.energies(x, p, True))


def schedule(kind):
    return DT / 2 if kind == "half" else DT, LONG if kind == "long" else TMAX


def load(folder, kind, t, mode, inputs=None):
    with np.load(folder / kind / f"{t}-{mode}.npz", allow_pickle=False) as f:
        y, ids, meta = f["values"], f["indices"], json.loads(str(f["meta"]))
    dt, duration = schedule(kind)
    n = SIZES.get(kind, len(ids))
    check = {
        "mode": mode,
        "T_K": t,
        "seed": SEED,
        "n": n,
        "kind": kind,
        "radius_A": RADIUS,
        "columns": list(COLUMNS),
        "dt_fs": dt,
        "duration_fs": duration,
        "model_sha256": sha(ROOT / "model.json"),
        "outputs_sha256": digest(y),
    }
    if any(meta[k] != v for k, v in check.items()):
        raise ValueError("Unexpected experiment metadata")
    if (
        ids.dtype.kind not in "iu"
        or ids.shape != (n,)
        or np.any(ids < 0)
        or np.any(ids >= SIZE)
        or len(np.unique(ids)) != n
        or (kind != "long" and not np.array_equal(ids, np.arange(n)))
    ):
        raise ValueError("Wrong draws")
    if inputs is not None and digest(inputs[ids]) != meta["inputs_sha256"]:
        raise ValueError("Unpaired launch")
    validate(y, n, int(duration / dt))
    return meta, y, ids


def run(folder, kinds, temps, modes, batch, workers):
    engine = Pivot()
    model = load_model()
    for t in temps:
        samples = {}
        for mode in modes:
            key = mode == "combined"
            if key not in samples:
                x, info = initial(engine, params(model, mode), t)
                samples[key] = (x["flex"], info)
            initial_x, info = samples[key]
            for kind in kinds:
                if kind == "half" and not key:
                    continue
                dest = folder / kind / f"{t}-{mode}.npz"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    load(folder, kind, t, mode, initial_x)
                    continue
                dt, duration = schedule(kind)
                p = params(model, mode, dt, duration)
                if kind == "long":
                    _, previous, _ = load(folder, "main", t, mode, initial_x)
                    ids = np.flatnonzero(previous[:, 2] == 0)
                else:
                    ids = np.arange(SIZES[kind])
                x = initial_x[ids]
                gpu = kind in {"main", "half"}
                start = time.perf_counter()
                kernel = 0.0
                if gpu:
                    y, kernel = dispatch(engine, x, p, True, batch)
                elif len(ids):
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        chunks = np.array_split(x, min(len(ids), workers))
                        y = np.concatenate(
                            list(pool.map(lambda z, p=p: engine.run(z, p, True)[0], chunks))
                        )
                else:
                    y = np.empty((0, len(COLUMNS)))
                elapsed = time.perf_counter() - start
                validate(y, len(ids), int(duration / dt))
                meta = dict(
                    info,
                    mode=mode,
                    n=len(ids),
                    kind=kind,
                    dt_fs=dt,
                    duration_fs=duration,
                    radius_A=RADIUS,
                    columns=list(COLUMNS),
                    model_sha256=sha(ROOT / "model.json"),
                    inputs_sha256=digest(x),
                    outputs_sha256=digest(y),
                    device=engine.device if gpu else "CPU",
                    wall_s=elapsed,
                    gpu_s=kernel,
                    batch=batch if gpu else None,
                )
                if kind == "main":
                    meta["paired"] = {
                        "cpu": digest(x[:PREFIX]),
                        "half": digest(x[:HALF]),
                        "long": digest(x[y[:, 2] == 0]),
                    }
                tmp = dest.with_suffix(".part")
                with tmp.open("wb") as fp:
                    np.savez_compressed(
                        fp, meta=json.dumps(meta, allow_nan=False), values=y, indices=ids
                    )
                tmp.replace(dest)
                print(t, mode, kind, meta["device"], len(y), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--kinds", nargs="+", choices=("main", "half", "cpu", "long"), default=["main", "half"]
    )
    p.add_argument("--temps", nargs="+", type=int, choices=TEMPS, default=TEMPS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.out, a.kinds, a.temps, a.modes, a.batch, a.workers)
