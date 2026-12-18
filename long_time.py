"""Finite gas samples in an imposed light field. No trajectories are rescaled."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import time
from pathlib import Path

import numpy as np

from origins.kinetics import Network, local
from origins.planet import MECHANISM, Settings


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_run(folder, net, counts, volume, seconds, seed, light, native, origin):
    tic = time.perf_counter()
    result, waits, ids = net.integrate(counts, volume, seconds, seed, light, native)
    elapsed = time.perf_counter() - tic
    result.update(
        environment=net.env,
        initialization=origin,
        backend="C++" if native else "NumPy",
        elapsed_s=elapsed,
        thermal_directions=net.thermal_count,
        channels=len(net.eqs),
        scope="Known reaction channels in one homogeneous volume at fixed temperature, bath density and light. No individual atomic trajectories.",
        mechanism_sha256=digest(MECHANISM),
    )
    folder.mkdir(parents=True, exist_ok=False)
    data = io.StringIO()
    out = csv.writer(data, lineterminator="\n")
    out.writerow(["waiting_s", "reaction"])
    out.writerows((repr(float(dt)), net.eqs[i]) for dt, i in zip(waits, ids))
    path = folder / "events.csv.gz"
    path.write_bytes(gzip.compress(data.getvalue().encode(), mtime=0))
    result["events_sha256"] = digest(path)
    write(folder / "summary.json", result)
    verify(folder)
    return result


def verify(folder):
    row = json.loads((folder / "summary.json").read_text())
    path = folder / "events.csv.gz"
    if digest(path) != row["events_sha256"] or digest(MECHANISM) != row["mechanism_sha256"]:
        raise ValueError("Changed event stream or rate file")
    net = Network(row["environment"])
    if row["thermal_directions"] != net.thermal_count or len(net.eqs) != row["channels"]:
        raise ValueError("Changed network")
    n, scale = net.configure(row["initial"], row["volume_cm3"], row["light"])
    start = n.copy()
    ids = {s: i for i, s in enumerate(net.eqs)}
    waits = []
    hist = {}
    light = 0
    with gzip.open(path, "rt") as f:
        for evt in csv.DictReader(f):
            name = evt["reaction"]
            ix = ids[name]
            if scale[ix] <= 0 or np.any(n < net.react[ix]):
                raise ValueError("Impossible event")
            n += net.net[ix]
            waits.append(float(evt["waiting_s"]))
            hist[name] = hist.get(name, 0) + 1
            light += int(net.light[ix])
    if (
        min(waits, default=1) <= 0
        or not math.fsum(waits) <= row["seconds"]
        or len(waits) != row["event_count"]
    ):
        raise ValueError("Invalid elapsed time or reaction count")
    budget = dict(zip(net.elements, map(int, start @ net.formula)))
    if (
        net.unpack(n) != row["final"]
        or hist != row["counts"]
        or light != row["direct_photolysis"]
        or row["atoms"] != sum(budget.values())
        or budget != row["initial_elements"]
        or budget != row["final_elements"]
        or not np.array_equal(n @ net.formula, start @ net.formula)
    ):
        raise ValueError("Event replay mismatch")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    verify_command = sub.add_parser("verify")
    verify_command.add_argument("folder", type=Path)
    run = sub.add_parser("run")
    run.add_argument("folder", type=Path)
    run.add_argument("--seconds", type=float, default=3600.0)
    run.add_argument("--seed", type=int, default=420)
    run.add_argument("--ring", type=int, default=8)
    run.add_argument("--layer", type=int, default=0)
    run.add_argument("--dark", action="store_true")
    run.add_argument("--native", action="store_true")
    run.add_argument("--profile", choices=["archive", "no_ozone", "no_oxygen"], default="archive")
    run.add_argument("--bin-nm", type=float, choices=[0.05, 0.1, 0.2], default=0.1)
    size = run.add_mutually_exclusive_group()
    size.add_argument("--side-um", type=float, default=100.0)
    size.add_argument(
        "--sample", type=Path, help="Use actual starting counts of an atmospheric GPU run"
    )
    args = ap.parse_args()
    if args.command == "verify":
        r = verify(args.folder)
    else:
        model = Network(
            local(Settings(profile=args.profile, bin_nm=args.bin_nm), args.ring, args.layer)
        )
        if args.sample:
            src = json.loads(args.sample.read_text())
            if (
                src["scenario"] != "atmospheric-cell"
                or src["ring"] != args.ring
                or src["layer"] != args.layer
                or not math.isclose(src["temperature_K"], model.env["temperature_K"])
            ):
                raise ValueError("Inconsistent atmospheric sample")
            counts = src["counts"]
            volume = (src["box_A"] * 1.0e-8) ** 3
            origin = dict(gpu_start_sha256=src["initial_sha256"])
        else:
            counts, volume = model.initialize(args.side_um, args.seed)
            origin = dict(multinomial_seed=args.seed, side_um=args.side_um)
        r = save_run(
            args.folder,
            model,
            counts,
            volume,
            args.seconds,
            args.seed + 1,
            not args.dark,
            args.native,
            origin,
        )
    print(
        f"{r['atoms']:,} atoms as populations. {r['event_count']:,} known events in {r['seconds']:g} seconds, including {r['direct_photolysis']:,} direct photolyses. Element totals verified."
    )


if __name__ == "__main__":
    main()
