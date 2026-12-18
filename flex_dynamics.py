"""Matched collision sampling and accelerated first-passage trajectories."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from flex_fit import model
from flex_speed import dispatch
from flex_structure import CONV, KB, MASS, ROOT, planar, read, thermal

TEMPS = (292, 298, 500, 714)
MODES = ("small_rigid", "large_rigid", "large_flex")
N = 8192
SEED = 742981
RADIUS = 8.0
TMAX = 4000.0
DT = 0.25
R0 = 1.089560042109199
COLUMNS = (
    "closest_CC_A",
    "steps",
    "status",
    "sampled_peak_drift_eV",
    "end_drift_eV",
    "start_energy_eV",
    "max_abs_height_A",
    "max_abs_stretch_A",
)


def digest(x):
    return hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()


def coefficients(learned, mode, dt=DT, duration=TMAX):
    if mode not in MODES or not 0.025 <= dt <= 0.5 or not 1 <= duration <= 50000:
        raise ValueError("Unsupported propagation")
    m = read()
    co = model(learned, mode.split("_")[0])
    p = np.r_[m["r0_A"], m["elastic"], CONV, dt, duration, R0, co]
    if p.shape != (612,) or not np.isfinite(p).all():
        raise ValueError("Unexpected coefficients")
    return np.ascontiguousarray(p, dtype=np.float64)


def launch(T, n=N, seed=SEED, *, radius=RADIUS, energy_fn=None):
    if not 100 <= T <= 1000:
        raise ValueError("Outside supported temperatures")
    rng = np.random.default_rng(seed)
    # Repeat the same scaled draws across temperatures and all three models.
    b = radius * np.sqrt(rng.random(n))
    speed = np.sqrt(2 * rng.gamma(2.0, KB * T, size=n) / (0.5 * MASS.sum() * CONV))
    center = np.stack((b, np.zeros(n), np.sqrt(radius**2 - b * b)), axis=1)
    relative = np.stack((np.zeros(n), np.zeros(n), -speed), axis=1)
    rot = Rotation.random(2 * n, random_state=rng).as_matrix()
    raw = rng.normal(size=(2 * n, 4, 3)) * np.sqrt((KB * T / CONV) / MASS)[None, :, None]
    velocity = raw - np.einsum("i,nij->nj", MASS, raw)[:, None, :] / MASS.sum()
    rigid = planar(R0) @ rot
    # Project the same Cartesian momentum draws onto rigid rotation.
    L = np.einsum("i,nij->nj", MASS, np.cross(rigid, velocity))
    v_rig = np.zeros_like(velocity)
    v_rig[:, 1] = L
    mol = read()
    config, acceptance = thermal(mol, T, 2 * n, rng, energy_fn=energy_fn)
    xyz = config @ rot
    xyz -= np.einsum("i,nij->nj", MASS, xyz)[:, None, :] / MASS.sum()
    out = {}
    for mode, x, v in (("rigid", rigid, v_rig), ("flex", xyz, velocity)):
        x = x.reshape(n, 2, 4, 3).copy()
        v = v.reshape(n, 2, 4, 3).copy()
        x[:, 0] -= 0.5 * center[:, None, :]
        x[:, 1] += 0.5 * center[:, None, :]
        stop = 4 if mode == "flex" else 1
        v[:, 0, :stop] -= 0.5 * relative[:, None, :]
        v[:, 1, :stop] += 0.5 * relative[:, None, :]
        out[mode] = np.ascontiguousarray(np.c_[x.reshape(n, 24), v.reshape(n, 24)])
    return out, {
        "T_K": T,
        "seed": seed,
        "n": n,
        "acceptance": acceptance,
        "mean_b_squared": float(np.mean(b * b)),
        "mean_translation_eV": float(0.25 * MASS.sum() * CONV * np.mean(speed**2)),
    }


def buffer(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))


class Engine:
    library = "flex"
    width = 612

    def __init__(self):
        self.lib = ct.CDLL(
            "build/" + self.library + "." + ("dylib" if sys.platform == "darwin" else "so")
        )
        v = buffer(np.float64)
        self.lib.methyl_field.argtypes = [v, v, v, ct.c_uint]
        self.lib.methyl_field.restype = None
        self.lib.methyl_cpu.argtypes = [v, v, v, ct.c_uint, ct.c_uint]
        self.lib.methyl_cpu.restype = None
        self.lib.methyl_trace.argtypes = [v, v, v, ct.c_uint, v, ct.c_int]
        self.lib.methyl_trace.restype = None
        self.device = "CPU"
        if hasattr(self.lib, "methyl_gpu"):
            f = buffer(np.float32)
            self.lib.methyl_gpu.argtypes = [
                ct.c_char_p,
                f,
                f,
                f,
                ct.c_uint,
                ct.c_uint,
                ct.POINTER(ct.c_double),
            ]
            self.lib.methyl_gpu.restype = ct.c_char_p
            self.lib.methyl_error.restype = ct.c_char_p
            self.src = b"\n".join(
                (Path("native") / k).read_bytes() for k in ("flex_kernel.h", "flex_step.h")
            )

    def field(self, x, p, flex=True):
        if x.shape != (8, 3) or p.shape != (self.width,):
            raise ValueError("Invalid energy buffers")
        y = np.empty(25)
        self.lib.methyl_field(np.ascontiguousarray(x, dtype=np.float64), y, p, flex)
        return y[0], y[1:].reshape(8, 3)

    def run(self, initial, p, flex, metal=False, batch=2048):
        if (
            initial.ndim != 2
            or initial.shape[1] != 48
            or not 0 < len(initial) < 2**24
            or not 0 < batch <= 16384
            or p.shape != (self.width,)
            or not np.isfinite(initial).all()
        ):
            raise ValueError("Invalid inputs")
        dtype = np.float32 if metal else np.float64
        x = np.ascontiguousarray(initial, dtype=dtype)
        y = np.empty((len(x), 8), dtype=dtype)
        timer = ct.c_double()
        if metal:
            params = p.astype(dtype)
            for i in range(0, len(x), batch):
                section = x[i : i + batch]
                device = self.lib.methyl_gpu(
                    self.src, section, y[i:], params, len(section), int(flex), ct.byref(timer)
                )
                if not device:
                    raise RuntimeError(self.lib.methyl_error().decode())
                self.device = device.decode()
        else:
            self.lib.methyl_cpu(x, y, p, len(x), flex)
        if not np.isfinite(y).all() or not np.isin(y[:, 2], [-1, 0, 1, 2]).all():
            raise ArithmeticError("Invalid trajectory outputs")
        return y.astype(np.float64, copy=False), timer.value

    def trace(self, x, p, flex=True, stride=4):
        if x.shape != (48,) or p.shape != (self.width,) or stride < 1 or p[9] <= 0:
            raise ValueError("Invalid trace input")
        track = np.empty((math.ceil(p[10] / p[9] / stride) + 1, 8, 3))
        out = np.empty(8)
        self.lib.methyl_trace(np.ascontiguousarray(x), out, p, flex, track, stride)
        return track[: math.ceil(out[1] / stride)], out


def run(folder, backend, n, seed, dt, modes, temps, batch, ordered=False):
    metal = backend == "metal"
    if ordered and not metal:
        raise ValueError("Ordered dispatch is a Metal optimization")
    folder.mkdir(exist_ok=True, parents=True)
    learned = read(ROOT / "potential.json")
    sha = hashlib.sha256((ROOT / "potential.json").read_bytes()).hexdigest()
    solver = Engine()
    for T in temps:
        initial, info = launch(T, n, seed)
        for mode in modes:
            dest = folder / f"{T}-{mode}.npz"
            if dest.exists():
                raise FileExistsError(dest)
            kind = mode.split("_")[1]
            x = initial[kind]
            p = coefficients(learned, mode, dt)
            start = time.perf_counter()
            if ordered:
                y, gpu_time = dispatch(solver, x, p, kind == "flex", batch)
            else:
                y, gpu_time = solver.run(x, p, kind == "flex", metal, batch)
            meta = {
                **info,
                "model": mode,
                "batch": batch,
                "ordered": ordered,
                "inputs_sha256": digest(x),
                "potential_sha256": sha,
                "columns": COLUMNS,
                "device": solver.device,
                "step_fs": dt,
                "stop_fs": TMAX,
                "gpu_s": gpu_time,
                "elapsed_s": time.perf_counter() - start,
            }
            np.savez_compressed(dest, meta=json.dumps(meta), values=y)
            print(
                T,
                mode,
                meta["device"],
                round(meta["elapsed_s"], 3),
                np.unique(y[:, 2], return_counts=True),
                np.percentile(y[:, 3], [50, 99, 100]),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", choices=["metal", "cpu"], default="metal")
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--temperatures", choices=TEMPS, nargs="+", type=int, default=TEMPS)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Group similar flight times on Metal, then restore input order",
    )
    a = parser.parse_args()
    run(a.out, a.backend, a.n, a.seed, a.dt, a.modes, a.temperatures, a.batch, a.ordered)
