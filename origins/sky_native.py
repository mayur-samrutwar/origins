"""Optional independent CPU implementation of the atmospheric radiation kernel."""

import ctypes
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

LIB = (
    Path(__file__).resolve().parents[1]
    / "build"
    / ("sky.dylib" if sys.platform == "darwin" else "sky.so")
)


@lru_cache(None)
def kernel():
    if not LIB.is_file():
        raise RuntimeError("Build the optional solver with sh native/build_sky.sh")
    lib = ctypes.CDLL(str(LIB))
    d = ctypes.c_double
    n = ctypes.c_int
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.sky_field.argtypes = [n, n, n, array, array, array, d, d, array, array]
    lib.sky_field.restype = n
    return lib.sky_field


def solve(absorb, ray, photons, mu, albedo, threads):
    ab, sc, f = (np.ascontiguousarray(x, dtype=np.float64) for x in (absorb, ray, photons))
    if ab.ndim != 2 or sc.shape != ab.shape or f.shape != (ab.shape[1],):
        raise ValueError("Invalid spectral input dimensions")
    field = np.empty_like(ab)
    residual = np.empty_like(f)
    if kernel()(*ab.shape, threads, ab, sc, f, mu, albedo, field, residual):
        raise ArithmeticError("Native sky solver failed")
    return field, residual
