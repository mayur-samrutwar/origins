"""Package verified population and reaction counts for the browser's read-only views."""

import csv
import hashlib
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


def build_gas(dest, template, styles, web):
    """Ship each saved pair separately so a visitor downloads only one trajectory."""
    for route, folder in [
        ("gas", Path("native/results/rich")),
        ("surface", Path("evidence/planet/large-gpu")),
        ("long", Path("evidence/long/parcel")),
    ]:
        near = route == "surface"
        raw = (folder / "view.json").read_text().strip()
        data = json.loads(raw)
        summary = json.loads((folder / "summary.json").read_text())
        for name in ("atoms", "molecules", "initial_sha256", "final_sha256", "counts"):
            if data[name] != summary[name]:
                raise ValueError(f"GPU snapshot {name} does not match the trajectory")
        if (
            data["encounters"] != summary["distinct_molecule_pairs_under_2p5_A"]
            or data["candidates"] != summary["persistent_approaches"]
        ):
            raise ValueError("Unverified encounters")
        if route == "long":
            conditions = (
                "This sample comes from 0.5 km altitude in the global model. The starting gas contains nitrogen, CO₂ and water vapor at 290.5 K and 0.944 bar. "
                "One hour of separate reaction kinetics uses a much larger gas volume."
            )
            observations = (
                f"Over {summary['steps']:,} steps, {data['encounters']} different pairs of starting molecules came within 2.5 Å. "
                f"{data['candidates']} new contacts persisted for at least 50 fs. "
                "A close encounter alone cannot establish a chemical bond."
            )
        elif near:
            exposure = json.loads((folder.parent / "exposure.json").read_text())
            local = next(row for row in exposure["samples"] if row["sample"] == folder.name)
            if (
                local["summary_sha256"]
                != hashlib.sha256((folder / "summary.json").read_bytes()).hexdigest()
            ):
                raise ValueError("Exposure calculation refers to another simulation")
            prob = local["probability_at_least_one"]
            mantissa, power = f"{prob:.2e}".split("e")
            power = str(int(power)).translate(str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))
            conditions = (
                "This sample comes from the sunlit 0.5 km layer after one second in the atmospheric model. "
                "The starting mixture contains N₂, CO₂ and water vapor at 290.5 K and 0.944 bar. "
                "Trace species fell below the sampling resolution."
            )
            observations = (
                "No two different starting molecules came within 2.5 Å in this short window. "
                "The gas simulation does not absorb photons. A separate "
                '<a href="https://github.com/mayur-samrutwar/origins/blob/main/evidence/planet/exposure.json">exposure estimate</a> '
                f"gives a {mantissa} × 10{power} chance of even one direct UV breakup for this mixture over {data['fs']:g} fs."
            )
            if data["encounters"] or data["candidates"]:
                raise ValueError("Revise the interpretation for this gas sample")
        else:
            conditions = (
                "This hydrogen-rich sensitivity test starts 0.312 microseconds after the modeled shock arrived. "
                "The gas starts at 44.52 bar with translational velocities drawn at 2,472 K and internal velocities at 293 K. "
                "The mixture is a hypothesis."
            )
            observations = (
                f"{data['encounters']} distinct pairs of starting particles came within 2.5 Å. "
                "None met the new-bond distance criterion. The temporary stretches involved existing H₂ bonds. "
                "This run covers one ten-trillionth of a second."
            )
        selected = 'aria-current="page"'
        fields = dict(
            route=route,
            results=folder.as_posix(),
            methods="blob/main/TIMESCALES.md"
            if route == "long"
            else "blob/main/ATMOSPHERE.md"
            if near
            else "tree/main/native",
            long=selected if route == "long" else "",
            near=selected if near else "",
            hot=selected if route == "gas" else "",
            atoms=f"{data['atoms']:,}",
            particles=f"{data['molecules']:,}",
            species=len(data["species"]),
            fs=f"{data['fs']:g}",
            width=f"{data['length_A'] / 10:.2f}",
            encounters=data["encounters"],
            candidates=data["candidates"],
            observations=observations,
            conditions=conditions,
        )
        page = template("gas")
        for tag, value in fields.items():
            page = page.replace("{{" + tag + "}}", str(value))
        if "{{" in page:
            raise ValueError("Unfilled gas view")
        page = page.replace("/*STYLE*/", styles + web("gas.css")).replace(
            "/*CODE*/", "const DATA=" + raw + ";\n" + web("gas.js")
        )
        (dest / route).mkdir(exist_ok=True)
        (dest / route / "index.html").write_text(page)
