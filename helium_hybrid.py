"""Check a guarded Metal classifier on new draws against full CPU replay.

The thresholds were chosen after the production run. This is a numerical test
only, separate from the physical transfer calculation.
"""

import json
import time
from pathlib import Path

import numpy as np
from scipy.constants import electron_volt

from ethane_model import HCM
from helium_dynamics import STEP, Engine, draw
from helium_run import GRAINS, TEMPS, digest

N = 2048
SEED = 441677


def guard(y, threshold):
    return (
        (y[:, 5] != 1.0)
        | (np.abs(y[:, 0] + threshold) < 0.001)
        | (np.abs(y[:, 1]) > 0.0001)
        | (y[:, 3] < 2.25)
    )


def label(y, threshold):
    return np.where(y[:, 5] == 1.0, (y[:, 0] < -threshold).astype(int), -1)


def inputs():
    batch = []
    thresholds = []
    for t in TEMPS:
        for j in GRAINS:
            batch.append(draw(t, j, N, SEED))
            thresholds.append(np.full(N, (j + 0.5) * STEP * HCM / electron_volt))
    return np.vstack(batch), np.concatenate(thresholds)


def check(out):
    x, threshold = inputs()
    engine = Engine()
    # Warm up each backend. Both timed sections exclude input generation.
    engine.run(x[:32], 0.5, True)
    engine.run(x[:32], 0.25)
    begin = time.perf_counter()
    metal = engine.run(x, 0.5, True)
    hybrid = metal.copy()
    mask = guard(metal, threshold)
    if mask.any():
        hybrid[mask] = engine.run(x[mask], 0.25)
    a = label(hybrid, threshold)
    fast = time.perf_counter() - begin
    begin = time.perf_counter()
    reference = engine.run(x, 0.25)
    b = label(reference, threshold)
    full = time.perf_counter() - begin
    summary = {
        "device": engine.device,
        "n": len(x),
        "seed": SEED,
        "input_sha256": digest(x),
        "n_rechecked": int(mask.sum()),
        "metal_disagreements": int((label(metal, threshold) != b).sum()),
        "hybrid_disagreements": int((a != b).sum()),
        "unresolved": int((b < 0).sum()),
        "crossings": int((b == 1).sum()),
        "hybrid_s": fast,
        "cpu_s": full,
        "speedup": full / fast,
    }
    out.mkdir(exist_ok=True, parents=True)
    with (out / "hybrid.npz").open("xb") as f:
        np.savez_compressed(f, metal=metal, reference=reference, threshold=threshold)
    with (out / "hybrid.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(summary)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    check(p.parse_args().out)
