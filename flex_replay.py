"""Double-precision replays of matched draws, with a separate longer follow-up."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from flex_dynamics import DT, MODES, TEMPS, Engine, coefficients, launch
from flex_structure import ROOT, read

PREFIX = 256
LONG_FS = 24000.0


def replay(folder, out, workers):
    learned = read(ROOT / "potential.json")
    engine = Engine()
    results = {}

    def evaluate(t, mode, samples):
        key = f"{t}-{mode}"
        x = samples[mode.split("_")[1]]
        flex = mode.endswith("flex")
        with np.load(folder / "metal" / (key + ".npz"), allow_pickle=False) as data:
            y = data["values"]
        ids = np.flatnonzero(y[:, 2] == 0)
        reference, _ = engine.run(x[:PREFIX], coefficients(learned, mode), flex)
        p = coefficients(learned, mode, DT / 2, LONG_FS)
        follow = engine.run(x[ids], p, flex)[0] if len(ids) else np.zeros((0, 8))
        print(
            key,
            len(ids),
            "long replays,",
            int((reference[:, 2] != y[:PREFIX, 2]).sum()),
            "CPU/GPU status changes",
            flush=True,
        )
        return {key: reference, key + "-index": ids, key + "-long": follow}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = []
        for T in TEMPS:
            samples, _ = launch(T)
            tasks.extend(pool.submit(evaluate, T, m, samples) for m in MODES)
        for task in tasks:
            results.update(task.result())
    with out.open("xb") as f:
        np.savez_compressed(f, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    replay(a.folder, a.out, a.workers)
