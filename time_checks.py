"""Reproduce the hour-scale ensemble, independent rate checks and paired timings."""

import argparse
import time
from pathlib import Path
from statistics import median

import cantera as ct
import numpy as np
from scipy.constants import Boltzmann

from long_time import write
from origins.kinetics import Network, coefficients, local, source, thermal
from origins.planet import Settings

delta = ct.avogadro / 1.0e6


def check(T=290.5, density=2.3525268708426154e19):
    species = []
    for name, item in source()[0].items():
        s = ct.Species(name, item["composition"])
        s.thermo = ct.ShomatePoly2(10.0, 6000.0, 1.0e5, [1000.0] + 2 * coefficients(item, T))
        species.append(s)
    base = ct.Solution(thermo="ideal-gas", kinetics="gas", species=species)
    reactions = []
    expect = []
    for a, b, k, kr, kind, r in thermal(T, density):
        data = {"equation": r["equation"].replace("(+ M)", "(+M)"), "type": kind, "duplicate": True}
        for label, item in r.items():
            if "rate-constant" not in label:
                continue
            power = len(a) - 1 + (label == "low-P-rate-constant" or kind == "three-body")
            data[label] = {
                "A": float(item["A"]) * delta**power,
                "b": float(item["b"]),
                "Ea": float(item["Ea"]) * ct.gas_constant,
            }
        reactions.append(ct.Reaction.from_dict(data, base))
        use = density / delta if kind == "three-body" else 1.0
        expect.append([k * delta ** (len(a) - 1) / use, kr * delta ** (len(b) - 1) / use])
    gas = ct.Solution(thermo="ideal-gas", kinetics="gas", species=species, reactions=reactions)
    gas.TPX = T, density * 1.0e6 * Boltzmann * T, "N2:1"
    actual = np.array([gas.forward_rate_constants, gas.reverse_rate_constants]).T
    error = abs(actual / expect - 1.0)
    if not np.isfinite(error).all() or np.max(error) > 1.0e-9:
        raise ArithmeticError("Thermochemical rate mismatch")
    return dict(
        temperature_K=T,
        density_cm3=density,
        thermal_pairs=len(expect),
        cantera=ct.__version__,
        max_relative_error=list(error.max(axis=0)),
    )


def paired(net):
    counts, vol = net.initialize(100.0, 420)
    timings = [[], []]
    for mode in [0, 1]:
        net.integrate(counts, vol, 20.0, 421, native=mode)
    ref = None
    diff = 0.0
    for mode in [0, 1, 1, 0, 0, 1, 1, 0]:
        t = time.perf_counter()
        result, dt, ids = net.integrate(counts, vol, 3600.0, 421, native=mode)
        timings[mode].append(time.perf_counter() - t)
        if ref is None:
            ref = result, dt, ids
        elif not np.array_equal(ids, ref[2]) or result != ref[0]:
            raise ArithmeticError("Event streams differ")
        diff = max(diff, float(np.max(abs(dt / ref[1] - 1.0))))
    if diff > 1.0e-9:
        raise ArithmeticError("Event times differ")
    return dict(
        reference_s=timings[0],
        native_s=timings[1],
        speedup=median(timings[0]) / median(timings[1]),
        matched_events=len(ids),
        max_relative_wait_error=diff,
    )


def ensemble(net, mode, n, side=100.0):
    runs = []
    for i in range(n):
        seed = 420 + 2 * i
        counts, v = net.initialize(side, seed)
        if mode == "no_local_methane":
            counts["N2"] += counts.pop("CH4", 0)
        r, _, _ = net.integrate(counts, v, 3600.0, seed + 1, light=mode != "dark", native=True)
        ch = r["counts"]
        run = dict(
            seed=seed,
            atoms=r["atoms"],
            total=r["event_count"],
            photolysis=r["direct_photolysis"],
            methyl_associations=ch.get("CH3 + CH3 => C2H6", 0),
            max_bath_drift=r["max_particle_drift_fraction"],
        )
        for s in ["H2CO", "CH3OH", "C2H6", "CO", "H2", "OH", "O2"]:
            run[s] = r["final"].get(s, 0)
        runs.append(run)

    def stats(name):
        series = [r[name] for r in runs]
        return dict(
            mean=float(np.mean(series)),
            median=median(series),
            minimum=min(series),
            maximum=max(series),
        )

    return dict(
        side_um=side,
        seconds=3600.0,
        conditions={k: v for k, v in net.env.items() if k != "light"},
        stats={k: stats(k) for k in runs[0] if k != "seed"},
        runs=runs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--replicates", type=int, default=32)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    ref = Network(local(Settings(), 8, 0))
    audit = check(ref.env["temperature_K"], ref.env["density_cm3"])
    print(audit, flush=True)
    speed = paired(ref)
    print(speed, flush=True)
    write(args.folder / "benchmark.json", dict(audit=audit, performance=speed))
    for name, setting, ring in [
        ("sunlit", Settings(), 8),
        ("dark", Settings(), 8),
        ("no_local_methane", Settings(), 8),
        ("low_sun", Settings(), 4),
        ("no_ozone", Settings(profile="no_ozone"), 8),
        ("fine", Settings(bin_nm=0.05), 8),
    ]:
        net = Network(local(setting, ring, 0))
        case = ensemble(net, name, args.replicates)
        write(args.folder / (name + ".json"), case)
        print(
            name,
            {
                k: case["stats"][k]["median"]
                for k in ("photolysis", "methyl_associations", "C2H6", "H2CO")
            },
            flush=True,
        )

    for side in (50.0, 200.0):
        case = ensemble(ref, "sunlit", args.replicates, side)
        write(args.folder / f"width_{int(side)}.json", case)
        print(side, case["stats"]["C2H6"], flush=True)
