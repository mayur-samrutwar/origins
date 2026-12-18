"""Check sensitivity to thermal burn-in without refitting or selecting a model."""

import argparse
from pathlib import Path

import numpy as np

from flex_dynamics import TEMPS
from flex_structure import features, read, thermal
from pivot_fit import ROOT, load_model, save, sha
from pivot_run import Pivot, params


def check(engine, p, t, n=8192):
    mol = read()

    def energy(x):
        return engine.energies(x, p, True)

    samples = []
    for steps in (48, 192):
        seed = 7510936 + steps * 1000 + t
        x, accept = thermal(
            mol, t, n, np.random.default_rng(seed), iterations=steps, energy_fn=energy
        )
        f = features(x, p[0])
        values = np.column_stack(
            [energy(x), np.sqrt(2 * f[:, 4]), np.sqrt(2 * f[:, 0] / 3), np.sqrt(2 * f[:, 2] / 3)]
        )
        samples.append(
            {
                "steps": steps,
                "accept": accept,
                "seed": seed,
                "mean": values.mean(axis=0).tolist(),
                "se": (values.std(axis=0, ddof=1) / np.sqrt(n)).tolist(),
            }
        )
    short, long = samples
    z = np.subtract(short["mean"], long["mean"]) / np.hypot(short["se"], long["se"])
    return {"T_K": t, "n": n, "samples": samples, "difference_over_se": z.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    engine = Pivot()
    p = params(load_model())
    rows = [check(engine, p, t) for t in TEMPS]
    save(
        args.out,
        {
            "model_sha256": sha(ROOT / "model.json"),
            "rows": rows,
            "columns": ["internal_eV", "height_A", "rms_CH_displacement_A", "rms_HH_deviation_A"],
        },
    )
    print(np.max(abs(np.array([q["difference_over_se"] for q in rows]))))
