"""Score locked forecasts against the exact external table. No fitting."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

from scipy.constants import torr

from bath_benchmark import benchmark, methyl_rate
from ethane_audit import COMMIT, LOCK, locked, passes
from ethane_cases import GROUPS, rows
from ethane_forecast import predict
from ethane_model import ROOT, SINGLET, UNORDERED, capture, molecules


def summary(data, field):
    ratios = [r[field] / r["observed"] for r in data]
    log_ratios = [math.log(r) for r in ratios]
    return {
        "n": len(ratios),
        "inside_band": sum(abs(r[field] - r["observed"]) <= r["error"] for r in data),
        "within_twofold": sum(0.5 <= r <= 2.0 for r in ratios),
        "high": sum(r > 1 for r in ratios),
        "min_ratio": min(ratios),
        "max_ratio": max(ratios),
        "geometric_mean_ratio": math.exp(math.fsum(log_ratios) / len(data)),
        "geometric_mean_fold_error": math.exp(math.fsum(map(abs, log_ratios)) / len(data)),
    }


def pressure_response(data):
    a = sorted(data, key=lambda x: x["P_Pa"])

    def values(field):
        ratio = a[-1][field] / a[0][field]
        return {
            "last_over_first": ratio,
            "log_slope": math.log(ratio) / math.log(a[-1]["P_Pa"] / a[0]["P_Pa"]),
            "strictly_increasing": all(x[field] < y[field] for x, y in itertools.pairwise(a)),
        }

    return {key: values(key) for key in ("observed", "rate", "network")}


def compare(forecast, observations):
    data = []
    for pred, (case, element) in zip(forecast["predictions"], observations, strict=True):
        if any(pred[k] != v for k, v in case.items()):
            raise ValueError("Prediction and measurement conditions differ")
        measured = float(element.text)
        err = float(element.attrib["error"])
        if not (0 < err < measured < math.inf and 0 < pred["rate"] < math.inf):
            raise ValueError("Check the rate and absolute error units")
        network = methyl_rate(case["T_K"], case["P_Pa"])
        data.append(
            {
                **case,
                "observed": measured,
                "error": err,
                "rate": pred["rate"],
                "ratio": pred["rate"] / measured,
                "inside_band": abs(pred["rate"] - measured) <= err,
                "network": network,
                "network_ratio": network / measured,
                "conditional": pred["conditional"],
            }
        )
    return data


def earlier_checks():
    prior = benchmark()
    species = molecules()
    cases = [
        {"id": str(i), "gas": "He", "T_K": x["T_K"], "P_Pa": x["torr"] * torr}
        for i, x in enumerate(prior["points"])
    ]
    prediction, _ = predict(cases, species)
    for old, new in zip(prior["points"], prediction, strict=True):
        old["forecast"] = new["rate"]
        old["forecast_ratio"] = new["rate"] / old["measured"]
    for old in prior["high_pressure_limit"]:
        high = UNORDERED * SINGLET * capture(species["CH3"], species["CH3"], old["T_K"]) * 1.0e6
        old["forecast"] = high
        old["forecast_ratio"] = high / old["fitted"]
    return prior


def report(data, checks):
    def group(subset):
        return {"forecast": summary(subset, "rate"), "network": summary(subset, "network")}

    main = [r for r in data if r["tier"] == "primary"]
    if len(main) != 11 or len(data) != 182:
        raise ValueError("Incomplete benchmark")
    primary = group(main)
    grouped = {}
    for t in sorted({r["T_K"] for r in main}):
        sub = [r for r in main if r["T_K"] == t]
        grouped[str(int(t))] = {**group(sub), "pressure": pressure_response(sub)}
    archive = {
        name: group([r for r in data if r["study"] == name])
        for idx, name, _ in GROUPS
        if idx is not None
    }
    return {
        "commit": COMMIT,
        "lock": LOCK,
        "units": "cm^3 molecule^-1 s^-1, event coefficients",
        "band": "absolute experimentalRate error from the MESMER compilation, no confidence level inferred",
        "primary_pass": passes(checks) and primary["forecast"]["inside_band"] == len(main),
        "numerical_pass": passes(checks),
        "primary": primary,
        "by_temperature_K": grouped,
        "archived_tables": archive,
        "previous_references": earlier_checks(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", type=Path, default=ROOT / "audit.json")
    args = parser.parse_args()
    result = compare(locked(), rows(args.xml))
    score = report(result, json.loads(args.audit.read_text()))
    args.out.mkdir(exist_ok=True, parents=True)
    csv_path = args.out / "comparison.csv"
    json_path = args.out / "results.json"
    if csv_path.exists() or json_path.exists():
        raise FileExistsError("Use a new output directory")
    with csv_path.open("x", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    with json_path.open("x") as fh:
        json.dump(score, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print("Primary pass", score["primary_pass"])
    print(json.dumps(score["primary"], indent=2))
