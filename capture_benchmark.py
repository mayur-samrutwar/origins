"""Score Stage 2 without changing the locked association model or observations."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from capture_rates import CaptureModel, limit, load, potential, record_energy, surface
from capture_surface import BASIS, CONTROLS, LARGE, RADII, REF, ROOT, SEEDS
from ethane_audit import locked
from ethane_model import EH, HCM, molecules
from ethane_model import ROOT as PREVIOUS

COMMIT = "92d7d165fc315e36b17ddc06e53bcf2c5ed86dd7"
T_LIMITS = (292, 298, 500, 714)
TEMPS = sorted(set(T_LIMITS + (305, 515, 715)))


def fold(ratios):
    if not all(x > 0 and math.isfinite(x) for x in ratios):
        raise ValueError("Rates must be positive and finite for log error")
    return math.exp(math.fsum(abs(math.log(x)) for x in ratios) / len(ratios))


def checks(table):
    selected = []
    for basis, r, tag in table:
        if basis != LARGE or r == REF:
            continue
        small = potential(table, (BASIS, r, tag))
        large = potential(table, (LARGE, r, tag))
        selected.append(
            {
                "tag": tag,
                "radius_A": r,
                "control": tag in CONTROLS,
                "cc_cm": small,
                "aug_cm": large,
                "delta_cm": large - small,
            }
        )
    delta = np.array([p["delta_cm"] for p in selected if not p["control"]])
    if len(delta) != 24:
        raise ValueError("Missing diagnostic points")
    return {
        "basis_comparisons": selected,
        "far_residual_cm": {
            b: record_energy(table[b, REF, "face"]) * EH / HCM for b in (BASIS, LARGE)
        },
        "sampled_median_abs_difference_cm": float(np.median(abs(delta))),
        "sampled_max_abs_difference_cm": float(max(abs(delta))),
        "sampled_sign_changes": sum(
            p["cc_cm"] * p["aug_cm"] < 0 for p in selected if not p["control"]
        ),
    }


def high_diagnostics(table, m, radii):
    grid = surface(table, radii)
    variants = {
        "half_angles": surface(table, radii, half=True),
        "coarse_radii": surface(table, tuple(sorted(set(radii[::2]) | {radii[-1]}))),
        "no_counterpoise": surface(table, radii, kind="raw"),
        "casscf": surface(table, radii, kind="cas"),
    }
    variants.update({f"scramble_{i}": surface(table, radii, group=i) for i in range(len(SEEDS))})
    result = {}
    for T in TEMPS:
        d = limit(grid, m, T)
        high = d["high_cm3_s"]
        alternatives = {name: limit(view, m, T)["high_cm3_s"] for name, view in variants.items()}
        alternatives["half_step"] = limit(grid, m, T, step=5.0)["high_cm3_s"]
        alternatives["cut_48"] = limit(grid, m, T, cut=48.0)["high_cm3_s"]
        d["alternatives_cm3_s"] = alternatives
        d["relative_change"] = {name: k / high - 1 for name, k in alternatives.items()}
        d["flag_resolution"] = (
            max(
                d["inner_fraction"],
                d["outer_fraction"],
                abs(d["relative_change"]["half_angles"]),
                abs(d["relative_change"]["half_step"]),
            )
            > 0.05
        )
        if high > d["canonical_cm3_s"] * 1.000001:
            raise ArithmeticError("Energy-resolved flux exceeds canonical surface")
        result[T] = d
    return result


def pressure_series(grid, m, cases, step):
    rates = {}
    for T in sorted({p["T_K"] for p in cases}):
        model = CaptureModel(grid, m, T, step=step)
        for p in cases:
            if p["T_K"] == T:
                rates[p["id"]] = model.rate(p["P_Pa"], p["gas"])
        del model
    return rates


def predictions(table, radii=RADII):
    m = molecules()
    cases = [p for p in locked()["predictions"] if p["tier"] == "primary"]
    high = high_diagnostics(table, m, radii)
    grid = surface(table, radii)
    outputs = {}
    for label, view, step in (
        ("main", grid, 10.0),
        ("fine", grid, 5.0),
        ("half", surface(table, radii, half=True), 10.0),
    ):
        outputs[label] = pressure_series(view, m, cases, step)
    predictions = []
    for p in cases:
        key = p["id"]
        base = outputs["main"][key]
        predictions.append(
            {
                "id": key,
                "T_K": p["T_K"],
                "torr": p["pressure"],
                "stage1": p["rate"],
                "stage2": base["rate"],
                "conditional": base["conditional"],
                "tail_bound": base["tail_bound"],
                "half_step_change": outputs["fine"][key]["rate"] / base["rate"] - 1.0,
                "half_angles_change": outputs["half"][key]["rate"] / base["rate"] - 1.0,
            }
        )
    return high, predictions


def compare(high, rows):
    prior = json.loads((PREVIOUS / "results.json").read_text())
    limits = []
    for x in prior["previous_references"]["high_pressure_limit"]:
        T = x["T_K"]
        val = high[T]["high_cm3_s"]
        limits.append(
            {
                "T_K": T,
                "fit": x["fitted"],
                "stage1": x["forecast"],
                "stage2": val,
                "ratio": val / x["fitted"],
            }
        )
    if [x["T_K"] for x in limits] != list(T_LIMITS):
        raise ValueError("Unexpected reference grid")
    trends = {}
    for key in ("fit", "stage1", "stage2"):
        trends[key] = math.log(limits[-1][key] / limits[0][key]) / math.log(
            T_LIMITS[-1] / T_LIMITS[0]
        )
    err1 = fold([v["stage1"] / v["fit"] for v in limits])
    err2 = fold([v["ratio"] for v in limits])
    with (PREVIOUS / "comparison.csv").open() as fh:
        original = [r for r in csv.DictReader(fh) if r["tier"] == "primary"]
    for p, old in zip(rows, original, strict=True):
        if (
            p["id"] != old["id"]
            or float(old["T_K"]) != p["T_K"]
            or old["gas"] != "He"
            or p["torr"] != float(old["pressure"])
            or p["stage1"] != float(old["rate"])
        ):
            raise ValueError("Mismatch with original measurements")
        obs, err = float(old["observed"]), float(old["error"])
        p.update(
            observed=obs,
            error=err,
            ratio=p["stage2"] / obs,
            inside_band=abs(p["stage2"] - obs) <= err,
        )
    n_inside = sum(p["inside_band"] for p in rows)
    flag = any(q["flag_resolution"] for q in high.values()) or any(
        max(abs(v["half_step_change"]), abs(v["half_angles_change"])) > 0.05 for v in rows
    )
    return {
        "units": "cm^3 molecule^-1 s^-1",
        "reference_fit": limits,
        "temperature_exponent": trends,
        "high_fold_error": {"stage1": err1, "stage2": err2},
        "high_targets_met": trends["stage2"] < 0 and err2 < err1,
        "pressure_fold_error": {
            "stage1": fold([v["stage1"] / v["observed"] for v in rows]),
            "stage2": fold([v["ratio"] for v in rows]),
        },
        "pressure_above": sum(p["ratio"] > 1 for p in rows),
        "pressure_inside": n_inside,
        "pressure_count": len(rows),
        "resolution_flag": flag,
        "pressure_pass": n_inside == len(rows) and not flag,
    }


def run(path, out, extra=()):
    table = load(path, extra)
    radii = tuple(sorted((*RADII, *extra)))
    hi, points = predictions(table, radii)
    result = compare(hi, points)
    result.update(
        protocol_commit=COMMIT,
        surface_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        grid_A=radii,
        diagnostics=hi,
        checks=checks(table),
    )
    out.mkdir(exist_ok=True, parents=True)
    with (out / "pressure.csv").open("x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(points[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(points)
    with (out / "results.json").open("x") as fh:
        json.dump(result, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print({k: v for k, v in result.items() if k not in ("diagnostics", "checks", "reference_fit")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--surface", type=Path, default=ROOT / "surface.jsonl")
    parser.add_argument("--extra", nargs="+", type=float, default=[])
    args = parser.parse_args()
    run(args.surface, args.out, args.extra)
