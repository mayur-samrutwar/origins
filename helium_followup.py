"""Post-score checks of unresolved trajectories and numerical disagreements."""

import json

import numpy as np
from scipy.constants import electron_volt

from ethane_model import HCM
from helium_compare import read
from helium_dynamics import STEP, Engine, draw
from helium_points import ROOT
from helium_run import GRAINS, RUNS, SIZE, TEMPS, digest


def crossing(y, threshold):
    return (y[:, 0] < -threshold) & (y[:, 5] == 1)


def followup():
    engine = Engine()
    audited = []
    for t in TEMPS:
        for j in GRAINS:
            x = draw(t, j, SIZE)
            cutoff = (j + 0.5) * STEP * HCM / electron_volt
            hash_value = digest(x)
            results = {k: read(ROOT, k, t, j, hash_value)[1] for k in RUNS}
            ref = results["reference"]
            flags = ref[:, 5] != 1
            for arr in results.values():
                flags |= (arr[:, 5] != ref[:, 5]) | (crossing(arr, cutoff) != crossing(ref, cutoff))
            ix = np.flatnonzero(flags)
            if not len(ix):
                continue
            refined = [engine.run(x[ix], dt, extended=True) for dt in (0.125, 0.0625)]
            for k, i in enumerate(ix):
                audited.append(
                    {
                        "T_K": t,
                        "grain": j,
                        "index": int(i),
                        "excess_eV": cutoff,
                        "status": int(ref[i, 5]),
                        "original": {name: y[i].tolist() for name, y in results.items()},
                        "at_0.125_fs": refined[0][k].tolist(),
                        "at_0.0625_fs": refined[1][k].tolist(),
                    }
                )
    return {
        "cases": audited,
        "horizon_fs": 120000,
        "note": "Diagnostic only. Stage 2 transfer.csv remains fixed.",
    }


if __name__ == "__main__":
    data = followup()
    with (ROOT / "followup.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    for r in data["cases"]:
        print(
            r["T_K"],
            r["grain"],
            r["index"],
            r["status"],
            r["at_0.0625_fs"][4] * 0.0625,
            *(
                round((r[q][0] + r["excess_eV"]) * 1.0e6, 4)
                for q in ("at_0.125_fs", "at_0.0625_fs")
            ),
        )
