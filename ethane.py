"""Estimate first cooling of a captured methyl pair. Experimental model.

Output columns are temperature in kelvin, pressure in Torr, gas, event rate
coefficient in cm³ molecule⁻¹ s⁻¹, probability given reactive capture, and
collision frequency in s⁻¹. Only helium has a primary score, which failed.
"""

import argparse
import csv
import math
import sys
from itertools import product

from scipy.constants import torr

from ethane_forecast import predict
from ethane_model import BATHS, molecules


def run(temperatures, pressures, gases):
    cases = []
    for i, (t, p, g) in enumerate(product(temperatures, pressures, gases)):
        if not math.isfinite(t) or not 100 <= t <= 1000:
            raise ValueError("Use temperatures from 100 to 1000 K")
        if not 0 <= p * torr <= 1.0e9:
            raise ValueError("Pressure must be finite, nonnegative and at most 1 GPa")
        if g not in BATHS:
            raise ValueError(f"Unknown gas {g}")
        cases.append({"id": str(i), "T_K": t, "P_Pa": p * torr, "torr": p, "gas": g})
    # Separate the exact vacuum limit to avoid ratios of two zero rates
    # in the spectral verification used for the finite-pressure forecast.
    positive = [r for r in cases if r["P_Pa"] > 0]
    values = {r["id"]: r for r in predict(positive, molecules())[0]}
    for c in cases:
        r = values.get(c["id"])
        yield (
            c["T_K"],
            c["torr"],
            c["gas"],
            r["rate"] if r else 0.0,
            r["conditional"] if r else 0.0,
            r["frequency"] if r else 0.0,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", nargs="+", type=float, required=True, metavar="K")
    parser.add_argument("--pressure", nargs="+", type=float, required=True, metavar="TORR")
    parser.add_argument("--gas", nargs="+", choices=BATHS, default=["He"])
    args = parser.parse_args()
    try:
        result = list(run(args.temperature, args.pressure, args.gas))
    except ValueError as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["T_K", "pressure_torr", "gas", "rate_cm3_molecule_s", "conditional", "frequency_s"]
    )
    writer.writerows(result)
