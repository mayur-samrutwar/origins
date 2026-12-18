"""Generate locked, rate-free predictions for every condition."""

import argparse
import hashlib
import json
from pathlib import Path

from ethane_cases import DIGEST, SOURCE, conditions
from ethane_model import ROOT, Model, molecules


def fingerprints():
    files = [
        Path(name)
        for name in ("ethane_cases.py", "ethane_inputs.py", "ethane_model.py", "ethane_forecast.py")
    ]
    files.extend(sorted((ROOT / "molecules").glob("*.json")))
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def predict(cases, species, *, fast=True, check=True, **model_args):
    diagnostics = {}
    predictions = {}
    if len({a["id"] for a in cases}) != len(cases):
        raise ValueError("Duplicate identifiers")
    for T in sorted({a["T_K"] for a in cases}):
        sample = [a for a in cases if a["T_K"] == T]
        model = Model(species, T, **model_args)
        # Use the same operator for each pressure. For short series a direct
        # solve is cheaper than diagonalization.
        reuse = fast and len(sample) >= 8
        err = 0.0
        for i, case in enumerate(sample):
            P, gas = case["P_Pa"], case["gas"]
            result = model.rate(P, gas, fast=reuse)
            if reuse and check and i in (0, len(sample) - 1):
                direct = model.rate(P, gas)
                err = max(err, abs(result["rate"] / direct["rate"] - 1))
                if err > 1.0e-6:
                    raise ArithmeticError("Spectral and direct rates disagree")
            predictions[case["id"]] = {**case, **result}
        diagnostics[str(T)] = {
            **model.diagnostics,
            "spectrum": reuse,
            "direct_check_max_relative": err if reuse and check else None,
        }
        del model
    return [predictions[x["id"]] for x in cases], diagnostics


def forecast(cases):
    rows, grids = predict(cases, molecules())
    return {
        "source": SOURCE,
        "sha256": DIGEST,
        "inputs": fingerprints(),
        "units": {
            "rate": "cm^3 molecule^-1 s^-1",
            "frequency": "s^-1",
            "pressure": "as specified by unit",
        },
        "observable": "first cooling below the two-methyl threshold before breakup, event rate coefficient",
        "temperatures": grids,
        "predictions": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = forecast(conditions(args.xml))
    with args.out.open("x") as fh:
        json.dump(result, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(len(result["predictions"]), "predictions at", len(result["temperatures"]), "temperatures")
