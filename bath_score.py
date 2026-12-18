"""Export unrelaxed collision snapshots or score another potential. Standard library only."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("evidence/bath/primary")
COLUMNS = ("id", "interaction_eV", "radial_eV_A")


def rows(root=ROOT):
    path = root / "electronic.json"
    forces = json.loads((root / "forces.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != forces["source_sha256"]:
        raise ValueError("Coordinates and forces have different provenance")
    for r, f in zip(json.loads(path.read_text()), forces["rows"], strict=True):
        if r["id"] != f["id"]:
            raise ValueError("Mismatched reference")
        yield r, f


def export(dest, root=ROOT):
    dest.mkdir(parents=True, exist_ok=True)
    with (
        (dest / "frozen.xyz").open("w") as xyz,
        (dest / "ani.csv").open("w", newline="") as csvfile,
    ):
        table = csv.writer(csvfile, lineterminator="\n")
        table.writerow(COLUMNS)
        for r, f in rows(root):
            axis = " ".join(map(str, f["outward_unit_vector"]))
            print(len(r["species"]), file=xyz)
            print(
                f'id={r["id"]} first_size={r["first_size"]} outward="{axis}" '
                'Properties=species:S:1:pos:R:3 pbc="F F F"',
                file=xyz,
            )
            for symbol, position in zip(r["species"], r["xyz_A"], strict=True):
                print(symbol, *position, file=xyz)
            table.writerow([r["id"], r["ani_mean_eV"], f["ani_radial_eV_A"]])


def score(table, root=ROOT):
    reference = {
        r["id"]: (r["coupled_cluster"]["ccsd_t_eV"], f["mp2_radial_eV_A"]) for r, f in rows(root)
    }
    errors = {}
    with table.open(newline="") as file:
        parser = csv.DictReader(file)
        if parser.fieldnames != list(COLUMNS):
            raise ValueError(f"Expected {COLUMNS}")
        for r in parser:
            i = int(r["id"])
            if i not in reference or i in errors or None in r:
                raise ValueError("Unknown or repeated snapshot or extra columns")
            predicted = [float(r[k]) for k in COLUMNS[1:]]
            if not all(map(math.isfinite, predicted)):
                raise ValueError("Non-finite input")
            errors[i] = [a - b for a, b in zip(predicted, reference[i])]
    if errors.keys() != reference.keys() or not errors:
        raise ValueError("Provide one prediction per frozen geometry")

    def mean_abs(column):
        return math.fsum(abs(row[column]) for row in errors.values()) / len(errors)

    return {
        "n": len(errors),
        "mae_vs_ccsd_t_eV": mean_abs(0),
        "mae_vs_mp2_eV_A": mean_abs(1),
        "errors_eV_eV_A": {str(i): errors[i] for i in sorted(errors)},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--export", type=Path)
    choice.add_argument("--score", type=Path)
    a = p.parse_args()
    if a.export:
        export(a.export, a.root)
    else:
        print(json.dumps(score(a.score, a.root), indent=2, allow_nan=False))
