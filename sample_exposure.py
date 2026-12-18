"""Estimate direct UV exposure at the scale of an archived atomic simulation.

This is a separate prediction from the atmospheric radiation field. The native
trajectory itself has no electronic excitation and does not absorb photons.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from origins.planet import Atmosphere, Settings, elemental
from planet import cell_bytes, verified


def exposure(counts, rates, seconds):
    """Independent first events under a fixed actinic field, without replenishment."""
    if not 0 <= seconds < math.inf or not counts:
        raise ValueError("Invalid exposure")
    for s, n in counts.items():
        if type(n) is not int or n < 0 or s not in rates or not 0 <= rates[s] < math.inf:
            raise ValueError(f"Missing or invalid population or photolysis rate for {s}")
    hazard = math.fsum(n * rates[s] for s, n in counts.items())
    expected = math.fsum(n * -math.expm1(-rates[s] * seconds) for s, n in counts.items())
    return dict(
        rate_s_1={s: rates[s] for s in counts},
        initial_events_per_s=hazard,
        expected_direct_dissociations=expected,
        probability_at_least_one=-math.expm1(-hazard * seconds) if hazard * seconds else 0.0,
    )


def compare(folder, paths, threads=0):
    report, cells = verified(folder)
    settings = Settings(**report["settings"])
    model = Atmosphere(settings, threads)
    if report["species"] != model.species or report["atom_target"] != model.target:
        raise ValueError("Atmospheric solver or profile changed")
    fields = {}
    results = []
    for path in paths:
        raw = (path / "summary.json").read_bytes()
        sample = json.loads(raw)
        if sample["scenario"] != "atmospheric-cell" or sample["outside_guard"] is not None:
            raise ValueError("Use a completed atmospheric GPU sample")
        ring, layer = sample["ring"], sample["layer"]
        frame = "initial" if sample["source_time_s"] == 0.0 else "final"
        source = cell_bytes(report, cells, ring, layer, frame)
        if hashlib.sha256(source).hexdigest() != sample["source_sha256"]:
            raise ValueError("GPU sample belongs to a different atmospheric cell or run")
        if (
            sample["steps"] != sample["planned_steps"]
            or sample["checked_frames"] != sample["steps"] + 1
        ):
            raise ValueError("Incomplete trajectory")
        counts = sample["counts"]
        if (
            sum(counts.values()) != sample["molecules"]
            or sum(elemental(counts).values()) != sample["atoms"]
            or not math.isclose(sample["duration_fs"], sample["steps"] * sample["dt_fs"])
        ):
            raise ValueError("Incorrect sample inventory or duration")
        if frame not in fields:
            model.nstep = 0 if frame == "initial" else settings.steps
            for (idx, when), (_, pop) in cells.items():
                if frame == when:
                    model.state[idx] = [pop[s] for s in model.species]
            model.snapshot()
            fields[frame] = model.light_rates()
        rates = Counter()
        for parent, rate in zip(model.parents, fields[frame][ring, layer]):
            rates[model.species[parent]] += float(rate)
        results.append(
            dict(
                sample=path.name,
                summary_sha256=hashlib.sha256(raw).hexdigest(),
                ring=ring,
                layer=layer,
                frame=frame,
                altitude_km=sample["altitude_km"],
                atoms=sample["atoms"],
                counts=counts,
                duration_fs=sample["duration_fs"],
                **exposure(counts, rates, sample["duration_fs"] * 1.0e-15),
            )
        )
    return dict(
        scope="Expected primary UV dissociations in a sample of this size and composition if illuminated. The GPU trajectories contain no photon absorption.",
        cells_sha256=report["sha256"]["cells.csv"],
        samples=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atmosphere", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("samples", nargs="+", type=Path)
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    result = compare(args.atmosphere, args.samples, args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for row in result["samples"]:
        print(
            row["sample"], f"{row['expected_direct_dissociations']:.4g} expected UV dissociations"
        )
