"""Generate additional gas snapshots with the parent continuum solver."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from origins.shock import BASE, evolve


def create(folder):
    folder.mkdir(parents=True, exist_ok=True)
    # Dry H2-rich sensitivity from DeWitt et al., with the same water fraction as BASE.
    dry = {"H2": 0.15, "CO2": 0.01, "CH4": 0.001, "N2": 0.839}
    wet = {k: x * (1.0 - BASE["H2O"]) for k, x in dry.items()}
    wet["H2O"] = BASE["H2O"]
    runs = [("uv", BASE, 1.0), ("dark", BASE, 0.0), ("hydrogen", wet, 0.0)]
    output = {}
    for name, mixture, sun in runs:
        meta, rows = evolve(
            1000.0, 0.0055, X=mixture, pulse_s=2.0e-6, rtol=2.0e-10, atol=1.0e-24, sun=sun
        )
        if meta["max_element_error"] > 1.0e-8 or meta["max_energy_error_J_kg"] > 0.01:
            raise ArithmeticError("Continuum balance check failed")
        row = min(rows, key=lambda r: abs(r["time_s"] - 3.0e-7))
        output[name] = dict(inputs=mixture, jump=meta)
        with (folder / f"{name}.csv").open("w") as f:
            table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            table.writeheader()
            table.writerows([rows[0], row, rows[-1]])
    (folder / "continuum.json").write_text(json.dumps(output, indent=2, default=float) + "\n")


if __name__ == "__main__":
    create(Path(__file__).resolve().parent / "inputs")
