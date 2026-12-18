"""Test basis sensitivity at the two approach points of each flexible passage."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from flex_electronic import TRIPLE, calculate, interaction, job
from flex_fit import from_lines
from flex_structure import ROOT, read


def compare(rows):
    reference = {d["id"]: d for d in from_lines(ROOT / "reference.jsonl")}
    paths = {d["id"]: d for d in read(ROOT / "paths.json")["rows"]}
    far = interaction(reference["tz-far"])
    result = []
    for row in rows:
        key = row["id"].removeprefix("tz-")
        p = paths[key]
        value = interaction(row) - far
        result.append(
            {
                "id": key,
                "cc_A": p["cc_A"],
                "predicted_eV": p["predicted_eV"],
                "aug_cc_pvdz_eV": p["observed_eV"],
                "aug_cc_pvtz_eV": value,
                "basis_change_eV": value - p["observed_eV"],
                "interpolation_error_eV": p["predicted_eV"] - p["observed_eV"],
            }
        )
    return result


def run(raw, out, workers):
    cases = [
        job("tz-" + d["id"], "trajectory_reference", d["xyz_A"], TRIPLE)
        for d in from_lines(ROOT / "paths.jsonl")
        if d["role"] == "path" and "-approach-" in d["id"]
    ]
    if len(cases) != 8:
        raise ValueError("Expected two samples for each temperature")
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(calculate, raw, p) for p in cases]
        for p, f in zip(cases, tasks, strict=True):
            f.result()
            rows.append(read(raw / (p["id"] + ".json")))
            print(p["id"], flush=True)
    with (out / "triple.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    with (out / "triple.json").open("x") as f:
        json.dump(compare(rows), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.raw, a.out, a.workers)
