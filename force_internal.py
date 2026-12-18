"""Post-score audit of isolated-methyl forces at actual launch and peak-bending frames."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_dynamics import TEMPS, Engine, coefficients, launch
from flex_structure import BASIS, HARTREE, features, planar, read
from force_run import SEED, SIZE, load
from force_samples import DT, ROOT
from force_validate import frozen, stats


def frames(folder):
    engine = Engine()
    params = coefficients(frozen()["forces"], "large_flex", DT)
    mol = read()
    for t in TEMPS:
        x = launch(t, SIZE, SEED)[0]["flex"]
        _, cpu, _ = load(folder, "cpu", t, "forces", x)
        for mode, mask in (
            ("cross", cpu[:, 2] == 2),
            ("return", (cpu[:, 2] == 1) & (cpu[:, 0] < 3.65)),
        ):
            ids = np.flatnonzero(mask)[:4]
            if len(ids) != 4:
                raise ValueError("Insufficient traces")
            for i in ids:
                xyz, y = engine.trace(x[i], params, stride=1)
                if not np.allclose(y, cpu[i]):
                    raise ArithmeticError("Replay mismatch")
                q = xyz.reshape(-1, 2, 4, 3)
                height = np.sqrt(2 * features(q, mol["r0_A"])[..., 4])
                step, side = np.unravel_index(np.argmax(height), height.shape)
                for label, j in (("launch", 0), ("peak", step)):
                    a = q[j, side].copy()
                    a -= a[0]
                    # At 12 A the interaction and its derivative are zero.
                    b = planar(mol["r0_A"]) + np.array([0.0, 0.0, 12.0])
                    energy, grad = engine.field(np.vstack([a, b]), params)
                    yield {
                        "T_K": t,
                        "index": int(i),
                        "time_fs": float(j * DT),
                        "side": int(side),
                        "mode": mode,
                        "sample": label,
                        "height_A": float(height[j, side]),
                        "xyz_A": a.tolist(),
                        "local_energy_eV": energy,
                        "local_force_eV_A": (-grad[:4]).tolist(),
                    }


def quantum(record):
    from pyscf import mp

    from ethane_inputs import BOHR, reference

    mol = read()
    ref = reference(list("CHHH"), np.array(record["xyz_A"]), BASIS)
    calc = mp.MP2(ref, frozen=1)
    calc.kernel()
    grad = calc.nuc_grad_method().kernel() * (HARTREE * 1e-10 / BOHR)
    if not np.isfinite(grad).all() or np.max(abs(grad.sum(axis=0))) > 1.0e-5:
        raise ArithmeticError("Non-conserving isolated gradient")
    return {
        **record,
        "ump2_Eh": float(calc.e_tot),
        "ump2_energy_eV": float(calc.e_tot - mol["energy_Eh"]) * HARTREE,
        "ump2_force_eV_A": (-grad).tolist(),
    }


def summarize(data):
    def group(rows):
        e = np.array([r["local_energy_eV"] - r["ump2_energy_eV"] for r in rows])
        f = np.array([np.subtract(r["local_force_eV_A"], r["ump2_force_eV_A"]) for r in rows])
        return {
            "frames": len(rows),
            "energy_eV": stats(e),
            "cartesian_force_eV_A": stats(f.ravel()),
            "over_scan": sum(r["height_A"] > 0.26 for r in rows),
        }

    return {k: group([r for r in data if r["sample"] == k]) for k in ("launch", "peak")}


def verify_gradients(folder):
    """Check the most discrepant internal force component per T and sample type."""
    from flex_structure import energy

    data = read(folder / "internal.json")["records"]
    out = []
    h = 0.0001
    for t in TEMPS:
        for label in ("launch", "peak"):
            cases = [r for r in data if r["sample"] == label and r["T_K"] == t]
            diff = np.array(
                [np.subtract(d["local_force_eV_A"], d["ump2_force_eV_A"]) for d in cases]
            )
            i, j, k = np.unravel_index(np.argmax(abs(diff)), diff.shape)
            r = cases[i]
            x = np.array(r["xyz_A"])
            dx = np.zeros_like(x)
            dx[j, k] = h
            left, right = energy(x - dx), energy(x + dx)
            fd = (left - right) / (2 * h)
            ref = r["ump2_force_eV_A"][j][k]
            out.append(
                {
                    "T_K": t,
                    "sample": label,
                    "index": r["index"],
                    "atom": int(j),
                    "axis": int(k),
                    "step_A": h,
                    "minus_eV": left,
                    "plus_eV": right,
                    "central_eV_A": fd,
                    "analytic_eV_A": ref,
                    "difference_eV_A": fd - ref,
                    "local_error_eV_A": diff[i, j, k],
                }
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        checks = verify_gradients(a.folder)
        with a.out.open("x") as fp:
            json.dump(checks, fp, indent=2, allow_nan=False)
            fp.write("\n")
        print(max(abs(r["difference_eV_A"]) for r in checks))
        raise SystemExit
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        tasks = [pool.submit(quantum, s) for s in frames(a.folder)]
        records = [f.result() for f in tasks]
    summary = summarize(records)
    with a.out.open("x") as fp:
        json.dump({"summary": summary, "records": records}, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print(summary)
