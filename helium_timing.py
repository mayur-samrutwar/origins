"""Paired timing on the same input and step size, including CPU fallback."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from helium_dynamics import Engine
from helium_hybrid import guard, inputs, label
from helium_run import digest


def measure():
    x, threshold = inputs()
    dt = 0.5
    engine = Engine()
    for gpu in (False, True):
        engine.run(x[:32], dt, gpu)
    times = {"hybrid": [], "cpu": []}
    mismatch = []
    guarded = []
    for i in range(3):
        result = {}
        for backend in ["cpu", "hybrid"] if i % 2 else ["hybrid", "cpu"]:
            start = time.perf_counter()
            gpu = backend == "hybrid"
            y = engine.run(x, dt, gpu)
            if gpu:
                mask = guard(y, threshold)
                guarded.append(int(mask.sum()))
                if mask.any():
                    y[mask] = engine.run(x[mask], dt, False)
            result[backend] = label(y, threshold)
            times[backend].append(time.perf_counter() - start)
        mismatch.append(int(np.sum(result["cpu"] != result["hybrid"])))
    ratio = statistics.median(times["cpu"]) / statistics.median(times["hybrid"])
    return {
        "n": len(x),
        "input_sha256": digest(x),
        "dt_fs": dt,
        "device": engine.device,
        "cpu_threads": 1,
        "elapsed_s": times,
        "median_ratio": ratio,
        "n_replayed": guarded,
        "classification_differences": mismatch,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = measure()
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result)
