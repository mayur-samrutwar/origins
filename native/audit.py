"""Scale estimates, finite composition, thermal preflight and UV resolution."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from parcel import apportion, atmosphere, prepare
from run import MINIMUM


def gas_scale():
    fractions = atmosphere("ambient")
    N_A = 6.02214076e23
    k = 1.380649e-23
    pressure = fractions["pressure_bar"] * 1.0e5
    density = pressure / (k * fractions["temperature_K"]) / 1.0e6
    molecules = {
        "N2": (2, 28.014),
        "H2O": (3, 18.015),
        "CH4": (5, 16.043),
        "CO2": (3, 44.009),
        "O2": (2, 31.998),
    }
    size = sum(molecules[k][0] * v for k, v in fractions["mole_fractions"].items())
    mass = sum(molecules[k][1] * v for k, v in fractions["mole_fractions"].items()) / 1000
    radius, gravity = 6371000.0, 9.81
    n = 4 * math.pi * radius**2 * pressure / (gravity * mass) * N_A
    return dict(
        pressure_Pa=pressure,
        T_K=fractions["temperature_K"],
        molecules_per_cm3=density,
        atoms_per_cm3=size * density,
        mean_molar_mass_kg_mol=mass,
        earth_radius_m=radius,
        gravity_m_s2=gravity,
        approximate_atmospheric_atoms=size * n,
        expected_CH4_per_45056=45056 * fractions["mole_fractions"]["CH4"],
    )


def uv_check():
    light, dark = (atmosphere(k) for k in ("uv", "dark"))
    a, b = light["mole_fractions"], dark["mole_fractions"]
    errors = {k: abs(a.get(k, 0) - b.get(k, 0)) for k in sorted(set(a) | set(b))}
    return dict(
        time_after_shock_s=light["source_time_s"],
        max_abs_change=max(errors.values()),
        species=max(errors, key=errors.get),
        differences=errors,
        counts_45056=[apportion(f, 45056) for f in (a, b)],
        counts_4096=[apportion(f, 4096) for f in (a, b)],
    )


def preflight(seed, fci=False):
    meta, state = prepare("hydrogen", 45056, seed, thermal=True, h2_fci=fci)
    i, j = state["bonds"].T
    x, sp = state["x"], state["species"]
    r = np.linalg.norm(x[i] - x[j], axis=1)
    cutoff = MINIMUM[sp[i], sp[j]]
    bad = np.where(r < cutoff)[0]
    return dict(
        seed=seed,
        h2_sampling="FCI curve" if fci else "harmonic",
        minimum_initial_bond_A=float(r.min()),
        atoms=len(x),
        molecules=meta["molecules"],
        temperature_K=meta["internal_velocity_K"],
        modes_sha256=meta["modes_sha256"],
        rejected=bool(len(bad)),
        short_initial_bonds=[
            dict(i=int(i[k]), j=int(j[k]), length_A=float(r[k]), cutoff_A=float(cutoff[k]))
            for k in bad
        ],
    )


def hydrogen_sensitivity():
    from hydrogen import sample_radius

    table = json.loads((Path(__file__).parent / "inputs/h2.json").read_text())
    T = atmosphere("hydrogen")["temperature_K"]
    points = np.linspace(0.0001, 0.9999, 9999)
    full = sample_radius(points, T, table)
    partial = sample_radius(points, T, table, limit=1.8)
    coarse = sample_radius(points, T, table, step=2)
    return dict(
        temperature_K=T,
        quantiles=[0.0001, 0.5, 0.9999],
        distance_A=full[[0, 4999, -1]].tolist(),
        max_delta_1p8_cutoff_A=float(np.max(np.abs(full - partial))),
        max_delta_0p02_grid_A=float(np.max(np.abs(full - coarse))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    results = dict(
        scale=gas_scale(),
        uv=uv_check(),
        h2=hydrogen_sensitivity(),
        hot_geometry_checks=[preflight(s, f) for f in (False, True) for s in (417, 418)],
    )
    args.out.write_text(json.dumps(results, indent=2) + "\n")
