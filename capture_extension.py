"""Check angle and radius convergence on a separate grid after initial scoring."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from capture_benchmark import TEMPS, compare, pressure_series
from capture_rates import limit, load, potential, validate
from capture_refine import EXTRA, more
from capture_surface import BASIS, COUNT, RADII, ROOT, SEEDS
from ethane_audit import locked
from ethane_model import molecules

REFINE = ROOT / "refinement.jsonl"
ALL_RADII = tuple(sorted((*RADII, *EXTRA)))


def extended(base=ROOT / "surface.jsonl", refinement=REFINE):
    data = load(base)
    with refinement.open() as f:
        additions = validate((json.loads(line) for line in f), plan=more())
    if set(data).intersection(additions):
        raise ValueError("Duplicate point in refinement")
    data.update(additions)
    return data


def grid(table, radii=ALL_RADII, count=2 * COUNT, group=None):
    tags = [
        f"g{idx}-{i:02d}"
        for idx in range(len(SEEDS))
        for i in range(count)
        if group is None or group == idx
    ]
    v = np.array([[potential(table, (BASIS, r, k)) for k in tags] for r in radii])
    return np.asarray(radii), v


def grids(tab):
    return {
        "full": grid(tab),
        "angles_only": grid(tab, RADII),
        "radii_only": grid(tab, count=COUNT),
        "fixed": grid(tab, RADII, COUNT),
    }


def study(tab):
    m = molecules()
    cases = [p for p in locked()["predictions"] if p["tier"] == "primary"]
    main = grids(tab)
    high = {}
    for t in TEMPS:
        d = limit(main["full"], m, t)
        rate = d["high_cm3_s"]
        change = {
            name: limit(g, m, t)["high_cm3_s"] / rate - 1
            for name, g in main.items()
            if name != "full"
        }
        change["half_step"] = limit(main["full"], m, t, step=5.0)["high_cm3_s"] / rate - 1
        d["relative_change"] = change
        d["scrambles"] = [limit(grid(tab, group=i), m, t)["high_cm3_s"] for i in range(len(SEEDS))]
        d["flag_resolution"] = (
            max(
                abs(change["half_step"]),
                abs(change["radii_only"]),
                abs(change["angles_only"]),
                d["inner_fraction"],
                d["outer_fraction"],
            )
            > 0.05
        )
        high[t] = d
    runs = {
        name: pressure_series(view, m, cases, 10.0)
        for name, view in main.items()
        if name != "fixed"
    }
    runs["half_step"] = pressure_series(main["full"], m, cases, 5.0)
    points = []
    for c in cases:
        k = c["id"]
        prediction = runs["full"][k]
        rate = prediction["rate"]
        points.append(
            {
                "id": k,
                "T_K": c["T_K"],
                "torr": c["pressure"],
                "stage1": c["rate"],
                "stage2": rate,
                "conditional": prediction["conditional"],
                "tail_bound": prediction["tail_bound"],
                "half_step_change": runs["half_step"][k]["rate"] / rate - 1.0,
                "half_angles_change": runs["radii_only"][k]["rate"] / rate - 1.0,
                "fewer_radii_change": runs["angles_only"][k]["rate"] / rate - 1.0,
            }
        )
    report = compare(high, points)
    if any(abs(r["fewer_radii_change"]) > 0.05 for r in points):
        report.update(resolution_flag=True, pressure_pass=False)
    report.update(
        diagnostics=high,
        radii_A=ALL_RADII,
        count=2 * COUNT * len(SEEDS),
        note="Post-score resolution check. No replacement of the fixed calculation.",
    )
    return report, points


def save(out, base, refinement):
    data, points = study(extended(base, refinement))
    data["extra_sha256"] = hashlib.sha256(refinement.read_bytes()).hexdigest()
    data["base_sha256"] = hashlib.sha256(base.read_bytes()).hexdigest()
    out.mkdir(exist_ok=True, parents=True)
    with (out / "refined.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    with (out / "refined.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(points)
    print(
        data["temperature_exponent"],
        data["high_fold_error"],
        data["pressure_fold_error"],
        data["resolution_flag"],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--surface", type=Path, default=ROOT / "surface.jsonl")
    parser.add_argument("--refinement", type=Path, default=REFINE)
    args = parser.parse_args()
    save(args.out, args.surface, args.refinement)
