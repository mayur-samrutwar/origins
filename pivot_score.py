"""Only this step compares both Stage 5 kinetic predictions with the known fit."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from flex_compare import deviation, differences, endpoint, full_rate, score
from flex_dynamics import RADIUS as OLD_RADIUS
from flex_dynamics import TEMPS
from flex_structure import read
from force_score import REFERENCE, RELATIVE_RANGE
from pivot_fit import MODES, ROOT, load_model, save, sha
from pivot_run import HALF, PREFIX, RADIUS, SEED, SIZE, load
from pivot_vrc import EVALUATE, SEEDS, SELECT, minimum_radius


def check_vrc(v, t):
    if v["T_K"] != t or v["select"]["sha256"] == v["evaluate"]["sha256"]:
        raise ValueError("Unexpected surface samples")
    for key, n in [("select", SELECT), ("evaluate", EVALUATE)]:
        if v[key]["n"] != n or v[key]["seed"] != SEEDS[key] + t:
            raise ValueError("Incorrect independent ensemble")
    for label, optimum in v["estimates"].items():
        best = min(
            (r for r in v["scan"] if label == "variable" or r["offset_A"] == 0),
            key=lambda r: r["k"],
        )
        if (
            optimum["offset_A"] != best["offset_A"]
            or optimum["separation_A"] != best["separation_A"]
            or optimum["selection_k"] != best["k"]
            or optimum["min_CC_A"] < 2.6 - 1e-9
            or optimum["separation_A"] < minimum_radius(optimum["offset_A"]) - 1e-9
            or optimum["n"] != EVALUATE
            or not 0 < optimum["ess"] <= EVALUATE + 1.0e-8
            or optimum["k"] <= 0
        ):
            raise ValueError("Inconsistent variational optimum")


def assess(folder):
    load_model()
    electronic = read(folder / "checks.json")
    vrc = read(folder / "vrc.json")
    signature = sha(ROOT / "model.json")
    if not electronic["model_sha256"] == signature == vrc["model_sha256"]:
        raise ValueError("Mismatched model")
    refs = {r["T_K"]: r["fit"] for r in read(REFERENCE)["reference_fit"]}
    hits = {k: [] for k in MODES}
    rows = []
    for t, v in zip(TEMPS, vrc["rows"], strict=True):
        check_vrc(v, t)
        rate = full_rate(t) * (RADIUS / OLD_RADIUS) ** 2
        runs = {}
        groups = {}
        draw = set()
        for mode in MODES:
            meta, y, _ = load(folder, "main", t, mode)
            runs[mode] = y
            hits[mode].append((y[:, 2] == 2).astype(float))
            if mode != "combined":
                draw.add(meta["inputs_sha256"])
            cpu_meta, cpu, _ = load(folder, "cpu", t, mode)
            long_meta, long, ids = load(folder, "long", t, mode)
            if not np.array_equal(ids, np.flatnonzero(y[:, 2] == 0)):
                raise ValueError("Missing follow-up")
            for item in (cpu_meta, long_meta):
                if item["inputs_sha256"] != meta["paired"][item["kind"]]:
                    raise ValueError("Mismatched follow-up launch")
            extended = y.copy()
            extended[ids] = long
            primary = score(y, rate)
            ratio = primary["k"] / refs[t]
            item = {
                "primary": primary,
                "n": SIZE,
                "ratio": ratio,
                "inside": abs(ratio - 1) <= RELATIVE_RANGE,
                "guard": int(np.sum(y[:, 2] == -1)),
                "drift": deviation(y),
                "acceptance": meta["acceptance"],
                "surfaces": {str(s): score(y, rate, s) for s in (2.75, 2.90, 3.12, 3.65, 4.0, 5.0)},
                "cpu_n": PREFIX,
                "cpu": differences(y[:PREFIX], cpu, rate),
                "followed": score(extended, rate),
                "followup_n": len(ids),
                "followup_new": int(np.sum(long[:, 2] == 2)),
                "device": meta["device"],
                "gpu_s": meta["gpu_s"],
                "wall_s": meta["wall_s"],
                "steps": int(y[:, 1].sum()),
                "max_height_A": float(y[:, 6].max()),
                "max_stretch_A": float(y[:, 7].max()),
            }
            if mode == "combined":
                hm, half, _ = load(folder, "half", t, mode)
                if hm["inputs_sha256"] != meta["paired"]["half"]:
                    raise ValueError("Unpaired timestep check")
                item.update(
                    half_n=HALF,
                    half=differences(y[:HALF], half, rate),
                    half_drift=deviation(half),
                    matched_drift=deviation(y[:HALF]),
                )
            groups[mode] = item
        if len(draw) != 1:
            raise ValueError("Outer update used different launches")
        change = {
            k: differences(runs[a], runs[b], rate)
            for k, a, b in [
                ("pair", "stage4", "outer"),
                ("internal", "outer", "combined"),
                ("total", "stage4", "combined"),
            ]
        }
        est = v["estimates"]["variable"]
        vr = est["k"] / refs[t]
        rows.append(
            {
                "T_K": t,
                "fit": refs[t],
                "trajectories": groups,
                "changes": change,
                "vrc": dict(
                    **est,
                    ratio=vr,
                    inside=abs(vr - 1) <= RELATIVE_RANGE,
                    metal_check=v["metal_check"],
                    fixed_carbon=v["estimates"]["carbon"],
                    passage_over_flux=groups["combined"]["primary"]["k"] / est["k"],
                ),
            }
        )
    fit = np.array([refs[t] for t in TEMPS])
    summary = {}
    for mode in MODES:
        summary[mode] = dict(
            **endpoint(hits[mode], fit, radius=RADIUS),
            inside=sum(r["trajectories"][mode]["inside"] for r in rows),
        )
    k = np.array([r["vrc"]["k"] for r in rows])
    se = np.array([r["vrc"]["se"] for r in rows])
    interval = math.log(TEMPS[-1] / TEMPS[0])
    exponent = math.log(k[-1] / k[0]) / interval
    err = 1.959964 * math.hypot(se[0] / k[0], se[-1] / k[-1]) / interval
    summary["vrc"] = {
        "mean_fold_error": float(np.exp(np.mean(abs(np.log(k / fit))))),
        "endpoint_exponent": exponent,
        "mc95": [exponent - err, exponent + err],
        "inside": sum(r["vrc"]["inside"] for r in rows),
    }
    return {
        "units": "cm^3 molecule^-1 s^-1",
        "model_sha256": signature,
        "electronic_checks": electronic["checks"],
        "seed": SEED,
        "summary": summary,
        "quantitative": {
            name: electronic["passes"] and summary[name]["inside"] == len(TEMPS)
            for name in ("combined", "vrc")
        },
        "rows": rows,
    }


def write(result, out):
    out.mkdir(exist_ok=True, parents=True)
    save(out / "results.json", result)
    with (out / "rates.csv").open("x", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(
            [
                "T_K",
                "method",
                "k",
                "lower95",
                "upper95",
                "fit",
                "ratio",
                "n",
                "crossings",
                "unresolved",
                "all_unresolved_cross",
                "followed_k",
                "offset_A",
                "surface_A",
            ]
        )
        for row in result["rows"]:
            t, ref = row["T_K"], row["fit"]
            for key, d in row["trajectories"].items():
                p = d["primary"]
                table.writerow(
                    [
                        t,
                        key,
                        p["k"],
                        *p["wilson95"],
                        ref,
                        d["ratio"],
                        d["n"],
                        p["hits"],
                        p["unresolved"],
                        p["if_all_unresolved_cross"],
                        d["followed"]["k"],
                        "",
                        "",
                    ]
                )
            z = row["vrc"]
            table.writerow(
                [
                    t,
                    "vrc",
                    z["k"],
                    *z["mc95"],
                    ref,
                    z["ratio"],
                    z["n"],
                    "",
                    "",
                    "",
                    "",
                    z["offset_A"],
                    z["separation_A"],
                ]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=ROOT)
    a = p.parse_args()
    report = assess(a.folder)
    write(report, a.out)
    print(report["summary"])
