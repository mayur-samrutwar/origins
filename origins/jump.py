"""Direct stochastic simulation with independent reaction and waiting-time draws."""

import ctypes as ct
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

LIB = (
    Path(__file__).resolve().parents[1]
    / "build"
    / ("jump.dylib" if sys.platform == "darwin" else "jump.so")
)
BLOCK = 8192


def reference(n, scale, ix, sub, net, seconds, draws, clock, waits, ids):
    # Recompute every channel and scan the cumulative distribution linearly.
    pop = np.empty(len(n) + 1, dtype=np.int64)
    pop[-1] = 1
    prop = np.empty_like(scale)
    for index, (r, u) in enumerate(draws):
        pop[:-1] = n
        prop[:] = scale
        for col, prior in zip(ix, sub):
            prop *= np.maximum(0, pop[col] - prior)
        np.cumsum(prop, out=prop)
        total = prop[-1]
        if not 0.0 <= total < math.inf:
            raise ArithmeticError("Invalid total propensity")
        if total == 0.0:
            return index
        dt = -math.log1p(-float(r)) / float(total)
        y = dt - clock[1]
        end = clock[0] + y
        if end > seconds:
            return index
        clock[1] = (end - clock[0]) - y
        clock[0] = end
        chosen = np.searchsorted(prop, min(u * total, math.nextafter(total, 0.0)), side="right")
        n += net[chosen]
        if n.min() < 0:
            raise ArithmeticError("Negative population")
        waits[index] = dt
        ids[index] = chosen
    return len(draws)


@lru_cache(None)
def compiled():
    if not LIB.exists():
        raise RuntimeError("Run sh native/build_jump.sh to use the native sampler")
    lib = ct.CDLL(str(LIB))

    def ptr(t):
        return np.ctypeslib.ndpointer(dtype=t, flags=("C_CONTIGUOUS", "ALIGNED"))

    f = lib.jump
    f.argtypes = [
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ptr(np.int64),
        ptr(np.float64),
        ptr(np.int64),
        ptr(np.int64),
        ptr(np.int64),
        ptr(np.float64),
        ptr(np.float64),
        ptr(np.float64),
        ptr(np.int32),
    ]
    f.restype = ct.c_int
    return f


def simulate(n, scale, ix, sub, net, seconds, seed, native, limit):
    if not 0.0 <= seconds < math.inf or not 1 <= limit <= 10000000:
        raise ValueError("Invalid exposure or event limit")
    s, k = len(n), len(scale)
    if not (
        s
        and k
        and s < 10000
        and k < 100000
        and ix.shape == (3, k)
        and sub.shape == ix.shape
        and net.shape == (k, s)
        and ix.min() >= -1
        and ix.max() < s
        and n.ndim == scale.ndim == 1
        and n.flags.writeable
        and n.min() >= 0
        and np.max(n) <= 10**15
        and np.max(np.abs(net.astype(float))) < 100
        and sub.min() >= 0
        and sub.max() <= 2
        and np.isfinite(scale).all()
        and scale.min() >= 0
    ):
        raise ValueError("Invalid mechanism or state")
    rng = np.random.default_rng(seed)
    clock = np.zeros(2)
    times = []
    channels = []
    count = 0
    while True:
        size = min(BLOCK, limit - count + 1)
        draws = rng.random((size, 2))
        # Avoid a zero waiting time in the exceptional case of a zero random draw.
        draws[draws[:, 0] == 0.0, 0] = 2.0**-54
        waits = np.empty(size)
        ids = np.empty(size, dtype=np.int32)
        if native:
            got = compiled()(s, k, size, seconds, n, scale, ix, sub, net, draws, clock, waits, ids)
        else:
            got = reference(n, scale, ix, sub, net, seconds, draws, clock, waits, ids)
        if not 0 <= got <= size:
            raise ArithmeticError("Native event update failed")
        count += got
        if count > limit:
            raise ArithmeticError("Event budget exceeded before requested time")
        times.append(waits[:got].copy())
        channels.append(ids[:got].copy())
        if got < size:
            break
    return np.concatenate(times), np.concatenate(channels)
