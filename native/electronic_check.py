"""Independent gas-dimer checks on real saved frames, with no feedback to dynamics."""

import argparse
import json
from pathlib import Path

import numpy as np

HARTREE = 27.211386245988


def extract(folder):
    from scipy.spatial import cKDTree

    root = json.loads((folder / "summary.json").read_text())
    box = root["box_A"]
    with np.load(folder / "initial.npz") as f:
        ids, names, sp = f["molecule"], f["names"], f["species"]
    best = None
    for frame in sorted(folder.glob("frame_*.npz")):
        with np.load(frame) as f:
            x = f["x"] % box
        ij = cKDTree(x, boxsize=box).query_pairs(3.0, output_type="ndarray")
        ij = ij[ids[ij[:, 0]] != ids[ij[:, 1]]]
        if not len(ij):
            continue
        d = x[ij[:, 0]] - x[ij[:, 1]]
        d -= box * np.rint(d / box)
        dist = np.linalg.norm(d, axis=1)
        k = dist.argmin()
        if best is not None and dist[k] >= best["separation_A"]:
            continue
        i, j = ij[k]
        a, b = ids[i], ids[j]
        index = np.r_[np.flatnonzero(ids == a), np.flatnonzero(ids == b)]
        pos = x[index] - x[i]
        pos -= box * np.rint(pos / box)
        best = dict(
            scenario=root["scenario"],
            frame=frame.name,
            initial_sha256=root["initial_sha256"],
            separation_A=float(dist[k]),
            molecules=[str(names[a]), str(names[b])],
            atom_ids=index.tolist(),
            species="".join("HCNO"[c] for c in sp[index]),
            first_size=int((ids == a).sum()),
            xyz_A=pos.tolist(),
        )
    if best is None:
        raise ValueError("No intermolecular approach within 3 A on saved frames. Use --save.")
    return best


def ab_initio(case):
    from pyscf import gto, lib, mp, scf

    lib.num_threads(3)
    n = case["first_size"]
    e_hf, e_mp2 = [], []
    if not set(case["molecules"]) <= set(("N2", "H2", "CO2", "H2O", "CH4", "CO")):
        raise ValueError("Only neutral, closed-shell dimers are supported by this audit")
    for ghost in (None, "A", "B"):
        atoms = []
        for k, (symbol, pos) in enumerate(zip(case["species"], case["xyz_A"])):
            label = "A" if k < n else "B"
            atoms.append((("ghost-" if label == ghost else "") + symbol, pos))
        mol = gto.M(atom=atoms, basis="cc-pvdz", unit="Angstrom", verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1.0e-11
        mf.kernel()
        if not mf.converged:
            raise ArithmeticError("RHF did not converge")
        corr = mp.MP2(mf)
        corr.kernel()
        e_hf.append(mf.e_tot)
        e_mp2.append(corr.e_tot)

    def interaction(energies):
        return float((energies[0] - energies[1] - energies[2]) * HARTREE)

    return dict(
        basis="cc-pVDZ", counterpoise=True, hf_eV=interaction(e_hf), mp2_eV=interaction(e_mp2)
    )


def neural(cases, weights):
    from validate import reference

    evaluate = reference(weights)
    for case in cases:
        n = case["first_size"]
        sp = np.array(["HCNO".index(s) for s in case["species"]])
        pos = np.array(case["xyz_A"])

        def energy(part):
            return evaluate(sp[part], pos[part], 36.0)[0]

        e = energy(slice(None)) - energy(slice(n)) - energy(slice(n, None))
        case.update(
            ani_mean_eV=float(e.mean()),
            ani_sigma_eV=float(e.std()),
            ani_members_eV=e.tolist(),
            ani_minus_mp2_eV=float(e.mean() - case["mp2_eV"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("extract")
    a.add_argument("out", type=Path)
    a.add_argument("runs", type=Path, nargs="+")
    b = sub.add_parser("compare")
    b.add_argument("input", type=Path)
    b.add_argument("weights", type=Path)
    b.add_argument("out", type=Path)
    args = p.parse_args()
    if args.command == "extract":
        cases = [extract(folder) for folder in args.runs]
        for case in cases:
            print(case["scenario"], case["molecules"], case["separation_A"], flush=True)
            case.update(ab_initio(case))
    else:
        cases = json.loads(args.input.read_text())
        neural(cases, args.weights)
        for case in cases:
            print(case["scenario"], case["mp2_eV"], case["ani_mean_eV"], case["ani_sigma_eV"])
    args.out.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
