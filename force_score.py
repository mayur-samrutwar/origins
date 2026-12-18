"""Blind-to-fit propagation is complete before this script reads the published comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from flex_compare import deviation, differences, endpoint, full_rate, score
from flex_dynamics import TEMPS
from flex_structure import read
from force_fit import MODELS
from force_run import HALF, PREFIX, RADII, SEED, SIZE, fingerprint, load
from force_samples import ROOT
from force_validate import frozen

REFERENCE = Path("evidence/capture/refined.json")
RELATIVE_RANGE = 0.43 / 5.66


def assess(folder):
    frozen()
    electronic = read(ROOT / "checks.json")
    if electronic["models_sha256"] != fingerprint():
        raise ValueError("Electronic test and dynamics used different models")
    ref = {r["T_K"]: r["fit"] for r in read(REFERENCE)["reference_fit"]}
    rows, paired = [], []
    hits = {name: [] for name in MODELS}
    for t in TEMPS:
        rate = full_rate(t)
        runs = {}
        inputs = set()
        for name in MODELS:
            meta, y, _ = load(folder, "main", t, name)
            inputs.add(meta["inputs_sha256"])
            runs[name] = y
            hits[name].append(y[:, 2] == 2)
            cpu_meta, cpu, _ = load(folder, "cpu", t, name)
            long_meta, long, ids = load(folder, "long", t, name)
            for check in (cpu_meta, long_meta):
                if check["inputs_sha256"] != meta["paired_inputs"][check["kind"]]:
                    raise ValueError("Unpaired CPU replay")
            if not np.array_equal(ids, np.flatnonzero(y[:, 2] == 0)):
                raise ValueError("Mismatched unresolved draws")
            followed = y.copy()
            followed[ids] = long
            primary = score(y, rate)
            ratio = primary["k"] / ref[t]
            r = {
                "T_K": t,
                "model": name,
                "n": SIZE,
                "primary": primary,
                "fit": ref[t],
                "ratio": ratio,
                "inside_prefactor_range": abs(ratio - 1) <= RELATIVE_RANGE,
                "guard": int((y[:, 2] == -1).sum()),
                "drift": deviation(y),
                "surfaces": {f"{a:.2f}": score(y, rate, a) for a in RADII},
                "cpu_n": PREFIX,
                "cpu_device": cpu_meta["device"],
                "cpu_change": differences(y[:PREFIX], cpu, rate),
                "replayed_n": len(ids),
                "replayed_crossings": int((long[:, 2] == 2).sum()),
                "replayed_guard": int((long[:, 2] == -1).sum()),
                "followed": score(followed, rate),
                "device": meta["device"],
                "kernel_s": meta["gpu_s"],
                "elapsed_s": meta["wall_s"],
                "steps": int(y[:, 1].sum()),
            }
            if name == "forces":
                half_meta, half, _ = load(folder, "half", t, name)
                if half_meta["inputs_sha256"] != meta["paired_inputs"]["half"]:
                    raise ValueError("Unpaired time step replay")
                r["half_n"] = HALF
                r["half_change"] = differences(y[:HALF], half, rate)
                r["half_guard"] = int((half[:, 2] == -1).sum())
                r["half_drift"] = deviation(half)
                r["matched_drift"] = deviation(y[:HALF])
            rows.append(r)
        if len(inputs) != 1:
            raise ValueError("Unpaired random draws")
        paired.append(
            {
                "T_K": t,
                "fresh_centers": differences(runs["stage3"], runs["energy"], rate),
                "added_forces": differences(runs["energy"], runs["forces"], rate),
                "total": differences(runs["stage3"], runs["forces"], rate),
            }
        )
    summary = {}
    for name in MODELS:
        groups = [r for r in rows if r["model"] == name]
        summary[name] = {
            **endpoint(hits[name], np.array([ref[t] for t in TEMPS])),
            "inside_prefactor_range": sum(r["inside_prefactor_range"] for r in groups),
            "electronic_pass": electronic["summary"][name]["pass_all"],
            "max_relative_change_2.9_A": max(
                r["surfaces"]["2.90"]["k"] / r["primary"]["k"] - 1 for r in groups
            ),
        }
    good = summary["forces"]["electronic_pass"] and summary["forces"][
        "inside_prefactor_range"
    ] == len(TEMPS)
    return {
        "units": "cm^3 molecule^-1 s^-1",
        "observable": "first inward carbon passage to 2.60 A by 4 ps",
        "seed": SEED,
        "models_sha256": fingerprint(),
        "primary_model": "forces",
        "passes_both_comparisons": good,
        "summary": summary,
        "paired": paired,
        "groups": rows,
    }


def write(report, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    with (out / "rates.csv").open("x", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(
            [
                "T_K",
                "model",
                "n",
                "hits",
                "unresolved",
                "k",
                "lower95",
                "upper95",
                "if_all_unresolved_cross",
                "followed_k",
                "fit",
                "ratio",
            ]
            + [f"k_{a:.2f}_A" for a in RADII]
        )
        for r in report["groups"]:
            p = r["primary"]
            table.writerow(
                [
                    r["T_K"],
                    r["model"],
                    r["n"],
                    p["hits"],
                    p["unresolved"],
                    p["k"],
                    *p["wilson95"],
                    p["if_all_unresolved_cross"],
                    r["followed"]["k"],
                    r["fit"],
                    r["ratio"],
                    *[r["surfaces"][f"{a:.2f}"]["k"] for a in RADII],
                ]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=ROOT)
    args = p.parse_args()
    result = assess(args.folder)
    write(result, args.out)
    print(result["summary"])
