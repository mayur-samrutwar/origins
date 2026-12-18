"""Benchmark GPU dispatch order without changing any trajectory or arithmetic."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from flex_structure import MASS, ROOT, read


def by_duration(x, flexible):
    # Approximate free-flight time to the point of closest approach. This
    # predicts workload only. Every draw still runs the full integrator.
    q = x.reshape(len(x), 2, 2, 4, 3)
    if flexible:
        centers = q.transpose(0, 1, 2, 4, 3) @ (MASS / MASS.sum())
    else:
        centers = q[:, :, :, 0, :]
    r, v = (centers[:, :, 1] - centers[:, :, 0]).transpose(1, 0, 2)
    near = -np.sum(r * v, axis=1) / np.sum(v * v, axis=1)
    return np.argsort(near, kind="stable")


def dispatch(engine, x, p, flexible, batch=8192, sort=True):
    order = by_duration(x, flexible) if sort else np.arange(len(x))
    y, t = engine.run(x[order], p, flexible, True, batch)
    result = np.empty_like(y)
    result[order] = y
    return result, t


def benchmark():
    from flex_dynamics import Engine, coefficients, digest, launch

    engine = Engine()
    learned = read(ROOT / "potential.json")
    rows = []
    for t in (298, 714):
        x = launch(t)[0]["flex"]
        p = coefficients(learned, "large_flex")
        engine.run(x[:128], p, True, True)
        baseline = None
        groups = [(2048, False), (8192, False), (8192, True)]
        for repeat in range(3):
            for batch, sort in groups[repeat:] + groups[:repeat]:
                start = time.perf_counter()
                y, kernel = dispatch(engine, x, p, True, batch, sort)
                elapsed = time.perf_counter() - start
                if baseline is None:
                    baseline = y
                if not np.array_equal(y, baseline):
                    raise ArithmeticError("Permutation changed the result")
                r = {
                    "T_K": t,
                    "repeat": repeat,
                    "batch": batch,
                    "sorted": sort,
                    "device": engine.device,
                    "wall_s": elapsed,
                    "kernel_s": kernel,
                    "outputs_sha256": digest(y),
                }
                rows.append(r)
                print(t, repeat, batch, sort, round(elapsed, 4), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.out.open("x") as f:
        json.dump(benchmark(), f, indent=2, allow_nan=False)
        f.write("\n")
