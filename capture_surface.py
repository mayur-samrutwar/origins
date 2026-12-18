"""Rigid CH3 + CH3 entrance surfaces. Every job is an independent electronic calculation."""

import argparse
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import qmc

ROOT = Path("evidence/capture")
MONOMER = Path("evidence/ethane/molecules/CH3.json")
RADII = (2.60, 2.85, 3.10, 3.35, 3.60, 3.85, 4.10, 4.35, 4.60, 5.0, 6.0)
SEEDS = (81067, 81071, 81073, 81077)
BASIS = "cc-pvdz"
LARGE = "aug-cc-pvdz"
REF = 20.0
COUNT = 32
# These special geometries are diagnostics only. They never enter the angular mean.
CONTROLS = {
    "face": [1.0, 1.0, 0.0, 0.0, 0.5],
    "eclipsed": [1.0, 1.0, 0.0, 0.0, 0.0],
    "edge": [0.0, 0.0, 0.0, 0.0, 0.5],
    "cross": [1.0, 0.0, 0.25, 0.0, 0.5],
}


def samples():
    # Each normal points into one hemisphere (a planar methyl is two-sided).
    # Uniform azimuth difference and two independent rotations modulo C3.
    for group, seed in enumerate(SEEDS):
        cube = qmc.Sobol(5, scramble=True, seed=seed).random_base2(int(math.log2(COUNT)))
        for i, u in enumerate(cube):
            yield f"g{group}-{i:02d}", u.tolist()


def frame(cos_theta, azimuth, roll):
    c = cos_theta
    s = math.sqrt(1 - c * c)
    a = 2 * math.pi * azimuth
    t = 2 * math.pi * roll / 3
    e = np.array([c * math.cos(a), c * math.sin(a), -s])
    f = np.array([-math.sin(a), math.cos(a), 0.0])
    return np.stack(
        (math.cos(t) * e + math.sin(t) * f, -math.sin(t) * e + math.cos(t) * f, np.cross(e, f))
    )


def geometry(x, u, r):
    return np.vstack((x @ frame(u[0], 0.0, u[3]), x @ frame(u[1], u[2], u[4]) + [0.0, 0.0, r]))


def task(tag, u, r, basis):
    return {"tag": tag, "unit_cube": u, "distance_A": r, "basis": basis}


def jobs(kind, radii=None):
    if kind == "main":
        for r in radii or RADII:
            for tag, u in samples():
                yield task(tag, u, r, BASIS)
    elif kind == "check":
        for basis in (BASIS, LARGE):
            for r in (REF, 3.10, 3.60, 4.10):
                for k, u in CONTROLS.items():
                    if r == REF and k != "face":
                        continue
                    yield task(k, u, r, basis)
    elif kind == "subset":
        for r in radii or (3.10, 3.60, 4.10):
            for tag, u in samples():
                if int(tag.split("-")[1]) < 2:
                    yield task(tag, u, r, LARGE)
    else:
        raise ValueError(kind)


def file_for(out, job):
    return out / job["basis"] / f"{job['distance_A']:.3f}" / (job["tag"] + ".json")


def solve(symbols, xyz, basis, mode, eri=None, strict=False):
    from pyscf import fci, gto, mcscf, mrpt, scf

    # A and B use the same basis layout as the dimer. Ghost centers change
    # one-electron terms only. Use the same two-electron integrals.
    labels = [
        ("ghost-" if (mode == "A" and i >= 4) or (mode == "B" and i < 4) else "") + s
        for i, s in enumerate(symbols)
    ]
    pair = mode == "pair"
    m = gto.M(
        atom=list(zip(labels, xyz, strict=True)),
        unit="Angstrom",
        basis=basis,
        spin=2 if pair else 1,
        verbose=0,
        max_memory=950,
    )
    m.incore_anyway = True
    hf = scf.ROHF(m)
    hf.chkfile = None
    hf.conv_tol = 2.0e-11 if strict else 2.0e-10
    hf.max_cycle = 110
    if eri is not None:
        hf._eri = eri
    hf.kernel()
    if not hf.converged:
        raise ArithmeticError("ROHF failed for " + mode)
    if pair:
        singlet = m.copy()
        singlet.spin = 0
        rhf = scf.RHF(singlet)
        rhf._eri = hf._eri
        rhf.chkfile = None
        mc = mcscf.CASSCF(rhf, 2, 2)
        mc.fcisolver = fci.direct_spin0.FCI(singlet)
    else:
        mc = mcscf.CASSCF(hf, 1, (1, 0))
    mc.chkfile = None
    mc.conv_tol = 1.0e-10 if strict else 1.0e-9
    mc.conv_tol_grad = 3.0e-6 if strict else 1.0e-5
    mc.max_cycle_macro = 90
    mc.kernel(hf.mo_coeff)
    if not mc.converged:
        raise ArithmeticError("CASSCF failed for " + mode)
    ss = fci.spin_op.spin_square0(mc.ci, mc.ncas, mc.nelecas)[0]
    occ = np.linalg.eigvalsh(mc.fcisolver.make_rdm1(mc.ci, mc.ncas, mc.nelecas))
    if abs(ss - (0.0 if pair else 0.75)) > 1.0e-6:
        raise ArithmeticError("Unexpected spin state")
    corr = float(mrpt.NEVPT(mc).kernel())
    if not (math.isfinite(mc.e_tot) and math.isfinite(corr) and corr < 0.0):
        raise ArithmeticError("Invalid energy")
    return {
        "rohf_Eh": float(hf.e_tot),
        "cas_Eh": float(mc.e_tot),
        "correlation_Eh": corr,
        "spin_squared": float(ss),
        "occupations": occ.tolist(),
    }, hf._eri


def point(job, *, reuse=True, strict=False):
    import pyscf

    pyscf.lib.num_threads(1)
    raw = MONOMER.read_bytes()
    mon = json.loads(raw)
    xyz = geometry(np.asarray(mon["xyz_A"]), job["unit_cube"], job["distance_A"])
    xy = xyz[:4, None, :] - xyz[None, 4:, :]
    item = {
        **job,
        "pyscf": pyscf.__version__,
        "monomer_sha256": hashlib.sha256(raw).hexdigest(),
        "min_interatomic_A": float(np.linalg.norm(xy, axis=2).min()),
    }
    eri = None
    for mode in ("pair", "A", "B"):
        item[mode], eri = solve(
            mon["symbols"] * 2, xyz, job["basis"], mode, eri if reuse else None, strict
        )
    return item


def calculate(where, job):
    out = file_for(where, job)
    if out.exists():
        old = json.loads(out.read_text())
        if (
            any(old[k] != v for k, v in job.items())
            or old["monomer_sha256"] != hashlib.sha256(MONOMER.read_bytes()).hexdigest()
        ):
            raise ValueError("Existing calculation has different inputs")
        return
    result = point(job)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(out)


def run(out, tasks, workers):
    start = time.perf_counter()
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(calculate, out, j): j for j in tasks}
        for i, f in enumerate(as_completed(tasks), 1):
            if f.exception():
                failures.append((tasks[f], str(f.exception())))
                print("Failed", tasks[f], f.exception(), flush=True)
            if i % 32 == 0 or i == len(tasks):
                print(i, "of", len(tasks), round(time.perf_counter() - start, 1), "s", flush=True)
    if failures:
        raise ArithmeticError(f"{len(failures)} missing points. Do not score.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--set", choices=("main", "check", "subset"), required=True)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--radii", type=float, nargs="+")
    args = parser.parse_args()
    run(args.out, list(jobs(args.set, args.radii)), args.workers)
