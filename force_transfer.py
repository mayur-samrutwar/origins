"""Additional diagnostics on earlier triple-zeta checks and where paths turn around."""

import argparse
import json
from pathlib import Path

import numpy as np

from flex_compare import full_rate, score
from flex_dynamics import TEMPS
from flex_fit import from_lines, model, predict
from flex_structure import ROOT as OLD
from flex_structure import read
from force_run import load
from force_samples import ROOT
from force_score import REFERENCE, RELATIVE_RANGE
from force_validate import frozen, stats


def transfer():
    # These Stage 3 path points were known but never training targets.
    high = read(OLD / "triple.json")
    paths = {r["id"]: r for r in from_lines(OLD / "paths.jsonl")}
    x = np.stack([paths[r["id"]]["xyz_A"] for r in high])
    dz = np.array([r["aug_cc_pvdz_eV"] for r in high])
    tz = np.array([r["aug_cc_pvtz_eV"] for r in high])
    values = {name: predict(x, model(m)) for name, m in frozen().items()}
    return {
        "basis_change": stats(tz - dz),
        "errors_eV": {
            k: {"aug_cc_pvdz": stats(v - dz), "aug_cc_pvtz": stats(v - tz)}
            for k, v in values.items()
        },
        "points": [
            {
                "id": r["id"],
                "aug_cc_pvdz_eV": dz[i],
                "aug_cc_pvtz_eV": tz[i],
                **{k: v[i] for k, v in values.items()},
            }
            for i, r in enumerate(high)
        ],
    }


def reach(folder):
    # An inner force modification cannot create a first visit to a more
    # distant surface. Include every still undecided trajectory in the bound.
    ref = {r["T_K"]: r["fit"] for r in read(REFERENCE)["reference_fit"]}
    result = []
    for t in TEMPS:
        _, y, _ = load(folder, "main", t, "forces")
        primary = score(y, full_rate(t))
        outer = score(y, full_rate(t), 3.12)
        above = y[:, 6] > 0.26
        result.append(
            {
                "T_K": t,
                "reached_3.12_A": outer["hits"],
                "reached_2.60_A": primary["hits"],
                "pass_fraction_given_3.12": primary["hits"] / outer["hits"],
                "outer_plus_all_unresolved": outer["if_all_unresolved_cross"],
                "upper95_with_unresolved": outer["upper95_with_unresolved"],
                "lower_reference_band": ref[t] * (1 - RELATIVE_RANGE),
                "over_umbrella_scan": int(above.sum()),
                "crossings_over_umbrella_scan": int((above & (y[:, 2] == 2)).sum()),
            }
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=ROOT)
    a = p.parse_args()
    result = {"prior_electronic": transfer(), "entrance": reach(a.folder)}
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
