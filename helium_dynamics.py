"""Helium scattering from a rigid, freely rotating ethane molecule."""

import ctypes as ct
import math
import sys
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, atomic_mass, electron_volt

from ethane_model import HCM, depth_cm, molecules, oscillator_counts, weights
from helium_points import RADII, ROOT
from helium_surface import SCALE, TERMS, fit, read

U = atomic_mass * 1.0e10 / electron_volt
SEED = 602729
STEP = 10.0
R_START = RADII[-1]
B_MAX = R_START
ROOT_NATIVE = Path("native")
COLUMNS = ("delta_rot_eV", "drift_eV", "angular_drift", "closest_A", "steps", "status")


def geometry():
    m = molecules()
    eth = m["C2H6"]
    mass = 1.0 / (1.0 / eth["mass_u"] + 1.0 / m["He"]["mass_u"])
    xyz = np.asarray(eth["xyz_A"])
    masses = np.array([12.0 if tag == "C" else 1.00782503223 for tag in eth["symbols"]])
    moments = masses @ (np.sum(xyz**2, axis=1)[:, None] - xyz**2)
    if not np.isclose(moments[0], moments[1]):
        raise ValueError("Requires a symmetric top")
    return mass, moments


def parameters(dt):
    if not 0.05 <= dt <= 1.0:
        raise ValueError("Use steps between 0.05 and 1 fs")
    mass, I = geometry()
    curve = fit(read(ROOT / "points.jsonl"))
    c = np.r_[mass, I[0], I[2], U, SCALE, dt, RADII, curve.c.transpose(1, 0, 2).ravel()]
    if len(c) != 1239 or len(TERMS) != 19 or not np.isfinite(c).all():
        raise ValueError("Unexpected coefficient layout")
    return np.ascontiguousarray(c)


def unit(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def draw(T, j, n, seed=SEED):
    # Uniform incoming area and Maxwell flux, independently of rotor state.
    # No rejection based on energy transfer, orientation or impact parameter.
    rng = np.random.default_rng([seed, int(T), j])
    mu, I = geometry()
    m = molecules()
    i = round(depth_cm(m) / STEP - 0.25) + j
    vib = oscillator_counts(m["C2H6"]["frequencies_cm"], STEP, i + 1)
    prob = vib[::-1] * weights(1.5, i + 1)
    k = rng.choice(i + 1, size=n, p=prob / prob.sum())
    rot = (k + 0.75) * STEP * HCM / electron_volt
    spin = np.sqrt(2 * rot[:, None] * I / U) * unit(rng, n)
    incoming = rng.gamma(2.0, Boltzmann * T / electron_volt, size=n)
    velocity = np.sqrt(2 * incoming[:, None] / (mu * U)) * unit(rng, n)
    direction = velocity / np.linalg.norm(velocity, axis=1)[:, None]
    normal = np.cross(direction, unit(rng, n))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    b = B_MAX * np.sqrt(rng.random(n))
    start = normal * b[:, None] - direction * np.sqrt(R_START**2 - b**2)[:, None]
    return np.ascontiguousarray(np.column_stack((start, velocity, spin)))


def vector_type(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))


class Engine:
    def __init__(self):
        name = "helium.dylib" if sys.platform == "darwin" else "helium.so"
        self.lib = ct.CDLL(str(Path("build") / name))
        vec = vector_type(np.float64)
        self.lib.he_cpu.argtypes = [vec, vec, vec, ct.c_uint]
        self.lib.he_cpu.restype = None
        self.lib.he_long.argtypes = [vec, vec, vec, ct.c_uint]
        self.lib.he_long.restype = None
        self.lib.he_field.argtypes = [vec, vec, vec]
        self.lib.he_field.restype = None
        self.device = "CPU"
        self.seconds = 0.0
        if hasattr(self.lib, "he_gpu"):
            f = vector_type(np.float32)
            self.lib.he_gpu.argtypes = [ct.c_char_p, f, f, f, ct.c_uint, ct.POINTER(ct.c_double)]
            self.lib.he_gpu.restype = ct.c_char_p
            self.lib.he_error.restype = ct.c_char_p
            self.source = (ROOT_NATIVE / "helium_kernel.h").read_bytes()

    def field(self, x, dt=0.5):
        pos = np.ascontiguousarray(x, dtype=np.float64)
        if pos.shape != (3,) or not np.isfinite(pos).all() or np.linalg.norm(pos) < RADII[0]:
            raise ValueError("Invalid position")
        out = np.empty(4)
        self.lib.he_field(pos, out, parameters(dt))
        return out

    def run(self, x, dt=0.5, metal=False, extended=False):
        if metal and extended:
            raise ValueError("The long replay uses double precision")
        if x.ndim != 2 or x.shape[1] != 9 or not 0 < len(x) < 2**28 or not np.isfinite(x).all():
            raise ValueError("Invalid trajectory buffer")
        dtype = np.float32 if metal else np.float64
        c = parameters(dt).astype(dtype)
        data = np.ascontiguousarray(x, dtype=dtype)
        out = np.empty((len(x), 6), dtype=dtype)
        if metal:
            if not hasattr(self.lib, "he_gpu"):
                raise RuntimeError("Requires Apple Metal")
            timer = ct.c_double()
            for start in range(0, len(data), 16384):
                batch = data[start : start + 16384]
                name = self.lib.he_gpu(
                    self.source, batch, out[start:], c, len(batch), ct.byref(timer)
                )
                if not name:
                    raise RuntimeError(self.lib.he_error().decode())
            self.seconds += timer.value
            self.device = name.decode()
        else:
            cpu = self.lib.he_long if extended else self.lib.he_cpu
            cpu(data, out, c, len(x))
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite trajectory")
        return out.astype(np.float64, copy=False)


def area_rate(T):
    mu = geometry()[0]
    return (
        math.pi
        * (B_MAX * 1.0e-10) ** 2
        * math.sqrt(8.0 * Boltzmann * T / (math.pi * mu * atomic_mass))
        * 1.0e6
    )
