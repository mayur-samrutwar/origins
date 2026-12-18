"""Run, independently replay, or sample a planet-scale atmospheric population."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from origins.planet import EARTH_TARGET, Atmosphere, Settings, elemental, unpack


def atom_integer(text):
    try:
        value = Decimal(text)
        if (
            not value.is_finite()
            or not Decimal("1e30") <= value <= Decimal("1e55")
            or value != value.to_integral_value()
        ):
            raise ValueError
        return int(value)
    except (InvalidOperation, ValueError):
        raise argparse.ArgumentTypeError(
            "Enter a whole number of atoms in the range 1e30–1e55"
        ) from None


def verified(folder):
    """Replay every reported reaction extent, independently of the array solver."""
    r = json.loads((folder / "summary.json").read_text())
    for name in ("history.csv", "events.csv", "cells.csv"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != r["sha256"][name]:
            raise ValueError(f"Checksum failed for {name}")
    target = r["atom_target"]
    if r["settings"]["atoms"] is not None and r["settings"]["atoms"] != target:
        raise ValueError("Requested budget differs from report")
    if sum(r["initial_atoms"].values()) != target or r["initial_atoms"] != r["final_atoms"]:
        raise ValueError("Global atom budget differs")
    expected = {(i, z) for i in range(len(r["angle_mu"])) for z in range(r["layers"])}
    if len(expected) != r["cells"]:
        raise ValueError("Cell count mismatch")
    totals = {"initial": Counter(), "final": Counter()}
    cells = {}
    with (folder / "cells.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["ring"]), int(row["layer"])
            pop = {s: int(row[s]) for s in r["species"]}
            frame = row["frame"]
            if (
                key not in expected
                or frame not in totals
                or min(pop.values()) < 0
                or (key, frame) in cells
            ):
                raise ValueError("Invalid cell record")
            cells[key, frame] = row, pop
            totals[frame].update(pop)
    if len(cells) != 2 * len(expected):
        raise ValueError("Missing cell")
    for frame, tally in totals.items():
        if dict(tally) != r[frame] or elemental(tally) != r[frame + "_atoms"]:
            raise ValueError("Inconsistent inventory")
    ledger = Counter()
    seen = set()
    with (folder / "events.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["ring"]), int(row["layer"])
            if key not in expected or key in seen:
                raise ValueError("Invalid event row")
            seen.add(key)
            start = cells[key, "initial"][1]
            end = cells[key, "final"][1]
            replay = start.copy()
            for eq in r["channels"]:
                n = int(row[eq])
                if n < 0 or (key[0] == 0 and n):
                    raise ValueError("Invalid reaction extent")
                ledger[eq] += n
                for gas, coefficient in unpack(eq).items():
                    replay[gas] += n * coefficient
            if replay != end or elemental(start) != elemental(end):
                raise ValueError(f"Cell reaction balance failed at {key}")
    if seen != expected or dict(ledger) != r["channels"]:
        raise ValueError("Ledger totals differ")
    if sum(v for k, v in ledger.items() if " + hv " in k) != r["primary_dissociations"]:
        raise ValueError("Incorrect primary event count")
    with (folder / "history.csv").open() as f:
        frames = list(csv.DictReader(f))
    if len(frames) != 1 + r["settings"]["steps"]:
        raise ValueError("Incorrect time grid")
    for i, row in enumerate(frames):
        gas = {s: int(row[s]) for s in r["species"]}
        if (
            min(gas.values()) < 0
            or elemental(gas) != r["initial_atoms"]
            or int(row["atoms"]) != target
        ):
            raise ValueError("Global inventory failed at frame " + str(i))
        if (i == 0 and gas != r["initial"]) or (i == len(frames) - 1 and gas != r["final"]):
            raise ValueError("History endpoint mismatch")
    return r, cells


def cell_bytes(r, cells, ring, layer, frame="final"):
    key = (ring, layer), frame
    if key not in cells:
        raise ValueError("Cell outside atmosphere")
    row, pop = cells[key]
    payload = dict(
        format="origins-atmospheric-cell-1",
        atoms_global=r["atom_target"],
        ring=ring,
        layer=layer,
        frame=frame,
        mu=float(row["mu"]),
        altitude_km=float(row["km"]),
        temperature_K=float(row["T_K"]),
        pressure_bar=float(row["bar"]),
        source_time_s=r["settings"]["seconds"] if frame == "final" else 0.0,
        cells_sha256=r["sha256"]["cells.csv"],
        particles=pop,
    )
    return (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()


def export_cell(folder, out, ring, layer, frame="final"):
    raw = cell_bytes(*verified(folder), ring, layer, frame)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        stream.write(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("folder", type=Path)
    choice = run.add_mutually_exclusive_group()
    choice.add_argument("--atoms", type=atom_integer, help="Exact integer count. Default 2.25e44")
    choice.add_argument(
        "--surface-bar", type=float, help="Infer an inventory from surface pressure"
    )
    run.add_argument("--angles", type=int, default=8, help="Gauss–Legendre daylight nodes")
    run.add_argument("--seconds", type=float, default=1.0)
    run.add_argument("--steps", type=int, default=4)
    run.add_argument(
        "--threads", type=int, default=0, help="0 for NumPy, 1–64 with sh native/build_sky.sh"
    )
    run.add_argument("--albedo", type=float, default=0.2)
    run.add_argument(
        "--sun", type=float, default=1.0, help="Nonnegative stellar scaling, 0 for dark control"
    )
    run.add_argument("--co2", type=float, help="Override CO2 mole fraction by exchange with N2")
    run.add_argument("--profile", choices=["archive", "no_oxygen", "no_ozone"], default="archive")
    run.add_argument("--radius-km", type=float, default=6371.0)
    run.add_argument("--gravity", type=float, default=9.81)
    run.add_argument("--bin-nm", type=float, choices=[0.2, 0.1, 0.05, 0.025], default=0.1)
    verify = sub.add_parser("verify")
    verify.add_argument("folder", type=Path)
    pick = sub.add_parser("cell")
    pick.add_argument("folder", type=Path)
    pick.add_argument("out", type=Path)
    pick.add_argument("--ring", type=int, required=True)
    pick.add_argument("--layer", type=int, required=True)
    pick.add_argument("--frame", choices=["initial", "final"], default="final")
    args = vars(p.parse_args())
    command = args.pop("command")
    folder = args.pop("folder")
    if command == "cell":
        export_cell(folder, **args)
        return
    if command == "run":
        if folder.exists():
            p.error("Use a new output folder")
        if args["atoms"] is None and args["surface_bar"] is None:
            args["atoms"] = EARTH_TARGET
        threads = args.pop("threads")
        Atmosphere(Settings(**args), threads=threads).run().save(folder)
    r, _ = verified(folder)
    print(f"{r['atom_target']:,} atoms in {r['cells']} population cells")
    print(
        f"Surface {r['surface_bar']:.7g} bar. {r['primary_dissociations']:.5g} primary UV events over {r['settings']['seconds']} s."
    )
    print("All initial, final and reaction inventories reconcile.")


if __name__ == "__main__":
    main()
