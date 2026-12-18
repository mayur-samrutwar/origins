"""Independent He–ethane interaction energies on the rigid staggered geometry."""

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path("evidence/helium")
ETHANE = Path("evidence/ethane/molecules/C2H6.json")
BASIS = "aug-cc-pvdz"
RADII = (
    2.15,
    2.35,
    2.55,
    2.75,
    2.95,
    3.15,
    3.35,
    3.55,
    3.8,
    4.1,
    4.45,
    4.85,
    5.4,
    6.2,
    7.2,
    8.5,
    10.0,
)
POLAR = 7
TWIST = 5


def jobs():
    yield "ref", 20.0, 1.0, 0.0
    nodes, _ = np.polynomial.legendre.leggauss(2 * POLAR)
    for j, r in enumerate(RADII):
        for i, u in enumerate(nodes[POLAR:]):
            for k in range(TWIST):
                yield f"surface-{j:02d}-{i}-{k}", r, float(u), (k + 0.5) * math.pi / (3 * TWIST)
    for i, (x, u, v) in enumerate(qmc.Sobol(3, scramble=True, seed=2669).random_base2(6)):
        yield f"test-{i:02d}", float(2.4 + 3.5 * x), float(u), float(v * math.pi / 3)


def vector(u, angle):
    s = math.sqrt(1.0 - u * u)
    return np.array([s * math.cos(angle), s * math.sin(angle), u])


def energy(case, fit=True):
    from pyscf import __version__, df, gto, mp, scf

    label, r, u, phi = case
    raw = ETHANE.read_bytes()
    data = json.loads(raw)
    x = np.vstack((data["xyz_A"], r * vector(u, phi)))
    result = {
        "name": label,
        "R_A": r,
        "mu": u,
        "phi_rad": phi,
        "pyscf": __version__,
        "basis": BASIS,
        "density_fit": fit,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    for mode in ("pair", "ethane", "helium"):
        labels = [
            ("ghost-" if (mode == "ethane" and i == 8) or (mode == "helium" and i < 8) else "") + s
            for i, s in enumerate(data["symbols"] + ["He"])
        ]
        m = gto.M(
            atom=list(zip(labels, x, strict=True)),
            unit="Angstrom",
            basis=BASIS,
            spin=0,
            verbose=0,
            max_memory=900,
        )
        mf = scf.RHF(m)
        if fit:
            mf = mf.density_fit(auxbasis=df.make_auxbasis(m))
        mf.chkfile = None
        mf.conv_tol = 1.0e-11
        mf.max_cycle = 90
        mf.kernel()
        if not mf.converged:
            raise ArithmeticError("SCF failure for " + label)
        pt = mp.MP2(mf, frozen=0 if mode == "helium" else 2)
        if fit:
            pt = pt.density_fit(auxbasis=df.make_auxbasis(m, mp2fit=True))
        pt.kernel(with_t2=False)
        result[mode] = [float(mf.e_tot), float(pt.e_corr)]
        del pt, mf, m
    return result


def calculate(case, folder, fit):
    dest = folder / (case[0] + ".json")
    if dest.exists():
        old = json.loads(dest.read_text())
        if (old["name"], old["R_A"], old["mu"], old["phi_rad"]) != case or old[
            "density_fit"
        ] != fit:
            raise ValueError("Checkpoint inputs changed")
        return
    data = energy(case, fit=fit)
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(dest)


def selected(fit):
    return [c for c in jobs() if fit or c[0] in ("ref", "test-00", "test-01", "test-02", "test-03")]


def run(folder, workers, fit):
    t = time.perf_counter()
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        queue = [pool.submit(calculate, c, folder, fit) for c in selected(fit)]
        for i, q in enumerate(as_completed(queue), 1):
            q.result()
            if i % 50 == 0 or i == len(queue):
                print(i, len(queue), round(time.perf_counter() - t, 1), flush=True)


def pack(folder, path, fit):
    data = []
    for case in selected(fit):
        d = json.loads((folder / (case[0] + ".json")).read_text())
        if (
            (d["name"], d["R_A"], d["mu"], d["phi_rad"]) != case
            or d["density_fit"] != fit
            or d["sha256"] != hashlib.sha256(ETHANE.read_bytes()).hexdigest()
        ):
            raise ValueError("Invalid calculation")
        data.append(d)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f:
        for d in data:
            f.write(json.dumps(d, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--pack", type=Path)
    a = parser.parse_args()
    if a.pack:
        pack(a.folder, a.pack, not a.direct)
    else:
        run(a.folder, a.workers, not a.direct)
