"""Matched quantum checks on fixed, unrelaxed geometries from the scattering screen."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, scf, mcscf, fci, lo
from scipy.linalg import block_diag

from fock import Fock, uhf
from quantum import indices, solve
from scatter import load


def select(record, trace, count=3):
    # First eligible ids, never ranked by strength or electronic result.
    sample = []
    for r in record["rows"]:
        if r["guard_step"] is not None:
            continue
        hits = [e for e in r["events"] if e["inter"] and e["duration_fs"] >= 50]
        if hits:
            e = min(hits, key=lambda e: (e["start_fs"], e["atoms"]))
            at = math.floor((e["start_fs"] + 50) / record["trace_stride_fs"])
            sample.append((r["id"], e["atoms"], at, "persistent"))
        if len(sample) >= count:
            break
    for r in record["rows"]:
        if r["guard_step"] is None and r["closest_A"] >= 2.5:
            i, j = 0, record["source"]["first_size"]
            x = trace[:, 0, r["id"]]
            d = np.linalg.norm(x[:, i] - x[:, j], axis=1)
            sample.append((r["id"], [i, j], int(d.argmin()), "miss"))
            break
    return sample


def oxygen_cas(mol):
    # Start with CH3 singly occupied and the three atomic 2p orbitals active.
    modes = []
    for a, b, spin in [(0, 4, 1), (4, 5, 2)]:
        part = gto.M(
            atom=[(mol.atom_symbol(i), mol.atom_coord(i)) for i in range(a, b)],
            unit="Bohr",
            basis=mol.basis,
            spin=spin,
            verbose=0,
        )
        h = scf.ROHF(part)
        h.chkfile = None
        h.kernel()
        if not h.converged:
            raise ArithmeticError("Fragment guess failed")
        modes.append(h.mo_coeff)
    k = modes[0].shape[1]
    mo = block_diag(*modes)
    order = [0, 1, 2, 3, k, k + 1, 4, k + 2, k + 3, k + 4, *range(5, k), *range(k + 5, mol.nao)]
    mo = lo.orth.vec_lowdin(mo[:, order], mol.intor_symmetric("int1e_ovlp"))
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf._eri = mol.intor("int2e", aosym="s8")
    spin = mol.spin
    mc = mcscf.CASSCF(mf, 4, ((5 + spin) // 2, (5 - spin) // 2))
    mc.chkfile = None
    mc.fix_spin_(shift=0.5, ss=0.25 * spin * (spin + 2))
    mc.state_average_([1 / 3] * 3)
    mc.conv_tol = 1e-10
    mc.conv_tol_grad = 2e-6
    mc.max_cycle_macro = 80
    mc.kernel(mo)
    if not mc.converged:
        raise ArithmeticError("State-averaged CASSCF failed")
    # Keep individual root densities separate even though orbitals are shared.
    rows = []
    c = mc.mo_coeff
    ca = c[:, mc.ncore : mc.ncore + 4]
    core = c[:, : mc.ncore]
    for ci, energy in zip(mc.ci, mc.e_states):
        s2 = float(fci.spin_op.spin_square0(ci, 4, mc.nelecas)[0])
        active = fci.direct_spin1.make_rdm1(ci, 4, mc.nelecas)
        dm = 2 * core @ core.T + ca @ active @ ca.T
        rows.append(dict(energy_Eh=float(energy), S2=s2, W_CO=float(indices(mol, dm)[0, 4])))
    return rows


def radical_guess(mol):
    """Opposite spin on the two separated radicals, without a bond constraint."""
    radicals = []
    for start, end in ((0, 4), (4, mol.natm)):
        part = gto.M(
            atom=[(mol.atom_symbol(i), mol.atom_coord(i)) for i in range(start, end)],
            unit="Bohr",
            basis=mol.basis,
            spin=1,
            verbose=0,
        )
        h = scf.UHF(part)
        h.chkfile = None
        h.kernel()
        if not h.converged:
            raise ArithmeticError("Isolated radical did not converge")
        radicals.append(h.make_rdm1())
    return np.stack([block_diag(radicals[0][s], radicals[1][1 - s]) for s in (0, 1)])


def geometry(mol, i, j, gpu, dm=None):
    mf, err = uhf(mol, gpu, dm=dm)
    w = indices(mol, mf.make_rdm1())
    s2 = float(mf.spin_square()[0])
    return dict(
        **err,
        energy_Eh=float(mf.e_tot),
        S2=s2,
        W=float(w[i, j]),
        spin_excess=s2 - mol.spin * (mol.spin + 2) / 4,
    )


def audit(run, incoming, out, key, metal, count):
    cfg, data = load(incoming, key)
    rec = json.loads((run / "summary.json").read_text())
    trace = np.load(run / "trace.npy", mmap_mode="r")
    if (
        rec["source"] != cfg
        or not np.array_equal(trace[0, 0], data["x"])
        or not np.array_equal(trace[0, 1], data["v"])
    ):
        raise ValueError("Initial positions or velocities differ")
    chosen = select(rec, trace, count)
    spins = {"oxygen": (1, 3), "methyl": (0, 2), "hydrogen": (0, 2), "hydroxyl": (1,)}[key]
    results = []
    from contextlib import nullcontext

    with Fock() if metal else nullcontext() as gpu:
        for trial, (i, j), at, kind in chosen:
            for step in (0, at):
                x = trace[step, 0, trial]
                frame = dict(
                    trial=trial,
                    kind=kind,
                    atoms=[i, j],
                    time_fs=step * rec["trace_stride_fs"],
                    x_A=x.tolist(),
                    distance_A=float(np.linalg.norm(x[i] - x[j])),
                    states=[],
                )
                for spin in spins:
                    mol = gto.M(
                        atom=list(zip(cfg["species"], x)), basis="6-31g*", spin=spin, verbose=0
                    )
                    row = dict(twice_spin=spin)
                    try:
                        row["uhf"] = geometry(mol, i, j, gpu)
                    except ArithmeticError as error:
                        row["uhf_failure"] = str(error)
                    if key == "oxygen":
                        try:
                            row["SA_CASSCF_5_4"] = oxygen_cas(mol)
                        except ArithmeticError as error:
                            row["cas_failure"] = str(error)
                    if key in ("hydrogen", "methyl") and spin == 0:
                        try:
                            row["opposite_fragment_spins"] = geometry(
                                mol, i, j, gpu, radical_guess(mol)
                            )
                        except ArithmeticError as error:
                            row["fragment_failure"] = str(error)
                        try:
                            mc, s2, occ = solve(mol)
                            w = indices(mol, mc.make_rdm1())
                            row["CASSCF_2_2"] = dict(
                                energy_Eh=float(mc.e_tot),
                                W=float(w[i, j]),
                                S2=s2,
                                occupations=occ.tolist(),
                            )
                        except ArithmeticError as error:
                            row["cas_failure"] = str(error)
                    frame["states"].append(row)
                results.append(frame)
                print(
                    key,
                    trial,
                    i,
                    j,
                    step,
                    kind,
                    round(frame["distance_A"], 3),
                    [round(v.get("uhf", {}).get("W", -1), 4) for v in frame["states"]],
                    flush=True,
                )
        record = dict(
            incoming_sha256=cfg["state_sha256"],
            key=key,
            basis="6-31g*",
            pyscf=pyscf.__version__,
            device=gpu.device if gpu else "CPU",
            builds=gpu.calls if gpu else 0,
            summary_sha256=hashlib.sha256((run / "summary.json").read_bytes()).hexdigest(),
            frames=results,
        )
        out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("incoming", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("key", choices=["oxygen", "methyl", "hydrogen", "hydroxyl"])
    p.add_argument("--metal", action="store_true")
    p.add_argument("--count", type=int, default=3)
    a = p.parse_args()
    audit(a.run, a.incoming, a.out, a.key, a.metal, a.count)
