"""Package verified population and reaction counts for the browser's read-only views."""

import csv
import json
from pathlib import Path

from origins.planet import elemental
from planet import verified

PARENTS = ("CO2", "H2O", "CH4", "O2", "O3")


def dataset(folder):
    report, cells = verified(folder)
    metadata = dict(
        atoms=str(report["atom_target"]),
        pressure=report["surface_bar"],
        elements={s: str(n) for s, n in report["initial_atoms"].items()},
        finalElements={s: str(n) for s, n in report["final_atoms"].items()},
        events=str(report["primary_dissociations"]),
        mu=report["angle_mu"],
        dz=report["dz_m"],
        seconds=report["settings"]["seconds"],
        layers=report["layers"],
        cells=[],
    )
    with (folder / "events.csv").open() as stream:
        total = 0
        for row in csv.DictReader(stream):
            key = int(row["ring"]), int(row["layer"])
            if len(metadata["cells"]) != key[0] * report["layers"] + key[1]:
                raise ValueError("Unexpected grid order")
            loc, counts = cells[key, "initial"]
            extent = [
                sum(int(v) for k, v in row.items() if k.startswith(gas + " + hv =>"))
                for gas in PARENTS
            ]
            total += sum(extent)
            metadata["cells"].append(
                [
                    float(loc["area_m2"]),
                    float(loc["km"]),
                    float(loc["T_K"]),
                    float(loc["bar"]),
                    str(sum(elemental(counts).values())),
                    *[str(n) for n in extent],
                ]
            )
        if total != int(metadata["events"]) or sum(int(row[4]) for row in metadata["cells"]) != int(
            metadata["atoms"]
        ):
            raise ValueError("Display data does not reconcile")
    return metadata


def build_atmosphere(dest, template, styles, web):
    archive = Path("evidence/planet")
    reports = {key: dataset(archive / key) for key in ("target", "bar", "no_ozone", "dark")}
    packed = json.dumps(reports, separators=(",", ":"), allow_nan=False)
    page = template("planet").replace("/*STYLE*/", styles + web("planet.css"))
    page = page.replace("/*CODE*/", "const RUNS=" + packed + ";\n" + web("planet.js"))
    (dest / "atmosphere").mkdir(exist_ok=True)
    (dest / "atmosphere/index.html").write_text(page)
