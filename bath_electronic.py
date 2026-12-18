"""Independent interaction energies of frozen, compact clusters from unsteered gas snapshots."""

import argparse
from pathlib import Path

import numpy as np

from bath import KEYS, write
from bath_report import read
from native.metal import HCNO


def cases(folder):
    """Pick the shortest eligible approach by pair, gas and endpoint availability."""
    m, s, e, _, _ = read(folder)
    picked = {}
    for j in np.argsort(e["closest_A"], kind="stable"):
        if e["closest_A"][j] >= 3.0:
            break
        c = s["channel"][j]
        k, a, b = e["where"][j]
        gas = m["species"][s["tags"][j - 2, s["mol"][b]]]
        bracketed = bool(e["first"][j] > 0 and e["last"][j] < m["steps"])
        key = (KEYS[c], gas, bracketed)
        if key in picked:
            continue
        n = int(s["size"][j])
        core = np.arange(s["offset"][j], s["offset"][j] + n)
        other = np.flatnonzero((s["group"] == j) & (s["mol"] == s["mol"][b]))
        ids = np.r_[core, other]
        q = e["closest_x"][ids] - e["closest_x"][a]
        q -= m["side_A"] * np.rint(q / m["side_A"])
        d = np.linalg.norm(q[:, None] - q[None], axis=-1)
        if np.ptp(q, axis=0).max() > 12 or abs(d[:n, n:].min() - e["closest_A"][j]) > 1.0e-10:
            continue
        # Avoid a restricted single-reference treatment of separated radicals.
        ch = d[0, 1:5] if c == 0 else np.r_[d[0, 1:4], d[4, 5:8]]
        if ch.min() < 0.85 or ch.max() > 1.40 or (c == 1 and not 1.25 <= d[0, 4] <= 1.85):
            continue
        picked[key] = {
            "id": int(s["ids"][j]),
            "channel": KEYS[c],
            "gas": gas,
            "bracketed": bracketed,
            "step": int(k),
            "fs": float(k * m["dt_fs"]),
            "separation_A": float(e["closest_A"][j]),
            "first_size": n,
            "atom_indices": ids.tolist(),
            "species": "".join(HCNO[i] for i in s["sp"][ids]),
            "xyz_A": q.tolist(),
            "source": m["output_sha256"],
        }
    return list(picked.values())


def interaction(case, basis):
    import pyscf
    from pyscf import gto, mp, scf

    n = case["first_size"]
    results = []
    gaps = []
    for ghost in (None, 0, 1):
        atoms = [
            (("ghost-" if int(i >= n) == ghost else "") + symbol, pos)
            for i, (symbol, pos) in enumerate(zip(case["species"], case["xyz_A"]))
        ]
        mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0, max_memory=1450)
        mf = scf.RHF(mol).density_fit()
        mf.conv_tol = 1.0e-10
        mf.kernel()
        if not mf.converged:
            raise ArithmeticError("Unconverged RHF")
        gap = mf.mo_energy[mf.mo_occ == 0].min() - mf.mo_energy[mf.mo_occ > 0].max()
        gaps.append(float(gap * 27.211386245988))
        # The ghost functions correct the basis-set superposition error.
        pt = mp.MP2(mf).density_fit(auxbasis=basis + "-ri")
        pt.kernel()
        results.append([float(mf.e_tot), float(pt.e_tot)])
    energies = np.array(results)
    hf, mp2 = (energies[0] - energies[1] - energies[2]) * 27.211386245988
    return {
        "basis": basis,
        "version": pyscf.__version__,
        "density_fitting": True,
        "counterpoise": True,
        "hartree_hf_mp2": results,
        "orbital_gaps_eV": gaps,
        "hf_eV": float(hf),
        "mp2_eV": float(mp2),
    }


def triples(case):
    """Evaluate frozen-core CCSD(T) with both ghost-fragment calculations."""
    from pyscf import cc, gto, scf

    n = case["first_size"]
    energies = []
    diagnostics = []
    for ghost in (None, 0, 1):
        atoms = [
            (("ghost-" if int(i >= n) == ghost else "") + symbol, pos)
            for i, (symbol, pos) in enumerate(zip(case["species"], case["xyz_A"]))
        ]
        frozen = sum(symbol in ("C", "O", "N") for symbol, pos in atoms)
        mol = gto.M(atom=atoms, basis="cc-pvdz", unit="Angstrom", verbose=0, max_memory=1500)
        mf = scf.RHF(mol)
        mf.conv_tol = 1.0e-11
        mf.kernel()
        if not mf.converged:
            raise ArithmeticError("CC reference did not converge")
        solver = cc.CCSD(mf, frozen=frozen)
        solver.conv_tol = 1.0e-9
        solver.conv_tol_normt = 1.0e-7
        solver.max_cycle = 80
        eris = solver.ao2mo()
        solver.kernel(eris=eris)
        if not solver.converged:
            raise ArithmeticError("Unconverged CCSD")
        correction = solver.ccsd_t(eris=eris)
        energies.append([float(solver.e_tot), float(solver.e_tot + correction)])
        diagnostics.append({"frozen": frozen, "t1_norm": float(np.linalg.norm(solver.t1))})
    val = np.array(energies)
    ccsd, ccsdt = (val[0] - val[1] - val[2]) * 27.211386245988
    return {
        "basis": "cc-pvdz",
        "counterpoise": True,
        "diagnostics": diagnostics,
        "hartree_ccsd_ccsd_t": energies,
        "ccsd_eV": float(ccsd),
        "ccsd_t_eV": float(ccsdt),
    }


def audit(weights, folder):
    from electronic_check import neural
    from pyscf import lib

    lib.num_threads(2)
    rows = cases(folder)
    for r in rows:
        r.update(interaction(r, "aug-cc-pvdz"))
        r["smaller_basis"] = interaction(r, "cc-pvdz")
        r["coupled_cluster"] = triples(r)
        print(r["id"], r["gas"], r["mp2_eV"], r["coupled_cluster"]["ccsd_t_eV"], flush=True)
    neural(rows, weights)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write(a.output, audit(a.weights, a.folder))
