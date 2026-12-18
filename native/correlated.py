"""Independent coupled-cluster checks at selected frozen geometries, never an MD force."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import cc, gto, scf
from scipy.optimize import root as find_root

from metal import MASS, CONV
from quantum import indices, EV
from scatter import load


def single(symbols, x, spin, pair, basis):
    mol = gto.M(atom=list(zip(symbols, x)), spin=spin, basis=basis, verbose=0)
    mf = scf.UHF(mol) if spin else scf.RHF(mol)
    mf.chkfile = None
    mf.conv_tol = 1e-11
    mf.max_cycle = 150
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError("Unconverged mean field")
    ncore = sum(s in "CNO" for s in symbols)
    solver = cc.CCSD(mf, frozen=ncore)
    solver.conv_tol = 1e-9
    solver.conv_tol_normt = 1e-7
    solver.max_cycle = 36 if spin else 100
    eris = solver.ao2mo()
    solver.kernel(eris=eris)
    iteration = {}
    if spin and not solver.converged:
        # Near the separated doublet limit, ordinary DIIS can stall. Keep the
        # same integrals and converge the same amplitude equations with Krylov.
        def residual(vector):
            amps = solver.vector_to_amplitudes(vector)
            return solver.amplitudes_to_vector(*solver.update_amps(*amps, eris)) - vector

        initial = solver.amplitudes_to_vector(solver.t1, solver.t2)
        retry = find_root(
            residual,
            initial,
            method="krylov",
            options=dict(maxiter=10, fatol=1e-10, line_search=None, jac_options=dict(rdiff=1e-6)),
        )
        if not retry.success:
            raise ArithmeticError("Krylov iteration did not converge")
        solver.max_cycle = 60
        solver.kernel(*solver.vector_to_amplitudes(retry.x), eris=eris)
        iteration["krylov_retry"] = dict(
            initial_residual=float(np.linalg.norm(residual(initial))),
            final_residual=float(
                np.linalg.norm(residual(solver.amplitudes_to_vector(solver.t1, solver.t2)))
            ),
        )
    if not solver.converged:
        raise ArithmeticError("Unconverged CCSD")
    row = dict(
        **iteration,
        hf_Eh=float(mf.e_tot),
        S2_HF=float(mf.spin_square()[0]),
        ccsd_Eh=float(solver.e_tot),
        core_orbitals=ncore,
        t1_norm=float(np.sqrt(sum(np.sum(t * t) for t in solver.t1))),
    )
    if spin:
        row["triples_Eh"] = float(solver.ccsd_t(eris=eris))
    else:
        solver.solve_lambda()
        if not solver.converged_lambda:
            raise ArithmeticError("Unconverged CCSD lambda")
        density = solver.make_rdm1(ao_repr=True)
        row["ccsd_W"] = float(indices(mol, density)[pair])
    return row


def sample(symbols, x, v, mass, spin, pair, step, dt, basis):
    i, j = pair
    row = dict(
        frame=int(step),
        time_fs=step * dt,
        atoms=[i, j],
        r_A=float(np.linalg.norm(x[i] - x[j])),
        kinetic_eV=float(np.sum(mass[:, None] * v * v) / (2 * CONV)),
        frame_sha256=hashlib.sha256(np.array([x, v]).tobytes()).hexdigest(),
    )
    try:
        row.update(single(symbols, x, spin, pair, basis))
    except ArithmeticError as e:
        row["failure"] = str(e)
    return row


def transfer(root, basis):
    # The first three positive OH trials were already chosen for the vertical audit.
    # Follow their recorded atom identities. Never interpolate or optimize a midpoint.
    meta, d = load(root / "incoming", "hydroxyl")
    saved = json.loads((root / "vertical/hydroxyl.json").read_text())
    with np.load(root / "screen/hydroxyl.npz") as p:
        for f in saved["frames"]:
            if f["kind"] != "persistent" or f["time_fs"] == 0:
                continue
            idx = list(p["ids"]).index(f["trial"])
            h, o = f["atoms"]
            x, v = p["x"][:, idx], p["v"][:, idx]
            if not (
                np.array_equal(x[0], d["x"][f["trial"]])
                and np.array_equal(v[0], d["v"][f["trial"]])
            ):
                raise ValueError("Different incoming trajectory")
            if not (1 <= h <= 4 and o == 5):
                yield dict(
                    trial=f["trial"], failure="Contact did not involve methane H and hydroxyl O"
                )
                continue
            stop = round(f["time_fs"] / 2)
            r = np.linalg.norm(x[:, h] - x[:, 0], axis=1)
            s = np.linalg.norm(x[:, h] - x[:, o], axis=1)
            # Closest distance balance on the first crossing of r_CH = r_OH.
            crossing = np.flatnonzero(r[: stop + 1] >= s[: stop + 1])
            if not len(crossing):
                yield dict(trial=f["trial"], failure="No change of nearest heavy atom")
                continue
            after = int(crossing[0])
            k = min((after - 1, after), key=lambda j: abs(r[j] - s[j]))
            if k <= 0:
                raise ValueError("No separated incoming frame")
            rows = []
            for t in (0, k) if basis == "aug-cc-pVDZ" else (0, k, stop):
                point = sample(meta["species"], x[t], v[t], MASS[d["sp"]], 1, (h, o), t, 2.0, basis)
                point["r_CH_A"] = float(r[t])
                if not ("failure" in point or (rows and "failure" in rows[0])):
                    first = rows[0] if rows else point
                    for method in ("ccsd", "ccsd_t"):
                        delta = point["ccsd_Eh"] - first["ccsd_Eh"]
                        if method == "ccsd_t":
                            delta += point["triples_Eh"] - first["triples_Eh"]
                        point[method + "_potential_minus_initial_total_eV"] = float(
                            delta * EV - first["kinetic_eV"]
                        )
                rows.append(point)
                print(f["trial"], t, point, flush=True)
            yield dict(trial=f["trial"], frames=rows)


def compact_singlet(root, name, basis):
    folder = root / "quantum" / name
    m = json.loads((folder / "summary.json").read_text())
    meta, d = load(root / "incoming", m["source"]["key"])
    if m["spin"] != 0 or m["source"] != meta:
        raise ValueError("Expected saved singlet trajectory")
    with np.load(folder / "trajectory.npz") as p:
        x, v, w = p["x"], p["v"], p["wbi"]
    radius = 1.55 if meta["key"] == "methyl" else 1.15
    at = np.flatnonzero(np.linalg.norm(x[:, 0] - x[:, 4], axis=1) <= radius)
    if not len(at):
        return dict(trajectory=name, cutoff_A=radius, frames=[])
    k = int(at[0])
    row = sample(meta["species"], x[k], v[k], MASS[d["sp"]], 0, (0, 4), k, m["dt_fs"], basis)
    row["trajectory_W"] = float(w[k, 0, 4])
    return dict(trajectory=name, cutoff_A=radius, frames=[row])


def check(root, mode, out, basis="cc-pVDZ"):
    record = dict(
        pyscf=pyscf.__version__,
        basis=basis,
        mode=mode,
        method="UCCSD(T)" if mode == "hydroxyl" else "RCCSD",
        cases=[],
    )
    for case in (
        transfer(root, basis) if mode == "hydroxyl" else [compact_singlet(root, mode, basis)]
    ):
        record["cases"].append(case)
    out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("hydroxyl", "h-singlet", "cc-singlet", "direct-singlet"))
    p.add_argument("out", type=Path)
    p.add_argument("--basis", choices=("cc-pVDZ", "aug-cc-pVDZ"), default="cc-pVDZ")
    a = p.parse_args()
    check(a.root, a.mode, a.out, a.basis)
