"""Post-score diagnostic. Re-evaluate deformations along sampled incoming paths."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_dynamics import DT, TEMPS, Engine, coefficients, launch
from flex_electronic import STEP, calculate, interaction, job
from flex_fit import error, model, predict
from flex_structure import ROOT, read


def select(archive, offset):
    # Use a disjoint block at each temperature since scaled draws are shared.
    y = archive[offset : offset + 64]
    criteria = ((y[:, 2] == 2), (y[:, 2] == 1) & (y[:, 0] > 2.9) & (y[:, 0] < 3.6))
    return [offset + int(np.flatnonzero(c)[0]) for c in criteria]


def paths(folder, learned):
    engine = Engine()
    p = coefficients(learned, "large_flex")
    points, traces = [], {}
    for j, t in enumerate(TEMPS):
        key = f"{t}-large_flex"
        x = launch(t)[0]["flex"]
        with np.load(folder / "cpu.npz", allow_pickle=False) as f:
            y = f[key]
        with np.load(folder / "metal" / (key + ".npz"), allow_pickle=False) as f:
            gpu = f["values"]
        for label, i in zip(("pass", "return"), select(gpu, 64 * j), strict=True):
            trace, result = engine.trace(x[i], p, stride=1)
            if not np.allclose(result, y[i]) or result[2] != gpu[i, 2]:
                raise ValueError("CPU and GPU disagree on selected path")
            cc = np.linalg.norm(trace[:, 4] - trace[:, 0], axis=1)
            prefix = f"{t}-{label}-{i}"
            traces[prefix] = trace[::4]
            samples = {"closest": int(cc.argmin())}
            if label == "pass":
                for r in (3.60, 3.10):
                    samples[f"approach-{r:.2f}"] = int(np.flatnonzero(cc <= r)[0])
            for name, step in samples.items():
                xyz = trace[step]
                key_id = f"{prefix}-{name}"
                points.append({**job(key_id, "path", xyz), "time_fs": step * DT, "cc_A": cc[step]})
                if name != "closest" or label == "return":
                    unit = (xyz[4] - xyz[0]) / cc[step]
                    for sign in (-1, 1):
                        changed = xyz.copy()
                        changed[4:] += sign * STEP * unit
                        points.append(job(f"{key_id}-{sign:+d}", "slope", changed))
    return points, traces


def assess(rows, learned):
    energies = {r["id"]: interaction(r) - learned["far_eV"] for r in rows}
    approx = predict(np.stack([r["xyz_A"] for r in rows]), model(learned))
    fitted = dict(zip(energies, approx, strict=True))
    output, residual = [], []
    for row in rows:
        if row["role"] != "path":
            continue
        key = row["id"]
        r = {k: row[k] for k in ("id", "cc_A", "time_fs")}
        r.update(observed_eV=energies[key], predicted_eV=fitted[key])
        if key + "-+1" in energies:

            def slope(table, key=key):
                return (table[key + "-+1"] - table[key + "--1"]) / (2 * STEP)

            r.update(observed_eV_A=slope(energies), predicted_eV_A=slope(fitted))
            residual.append(slope(energies) - slope(fitted))
        output.append(r)

    def stats(subset):
        return error(
            np.array([r["predicted_eV"] for r in subset]),
            np.array([r["observed_eV"] for r in subset]),
        )

    return {
        "rows": output,
        "by_region": {
            "3.60_A": stats([d for d in output if d["id"].endswith("3.60")]),
            "3.10_A": stats([d for d in output if d["id"].endswith("3.10")]),
            "last_before_pass": stats(
                [d for d in output if "-pass-" in d["id"] and d["id"].endswith("closest")]
            ),
            "closest_return": stats([d for d in output if "-return-" in d["id"]]),
        },
        "radial_rms_eV_A": float(np.sqrt(np.mean(np.square(residual)))),
    }


def run(folder, raw, out, workers):
    learned = read(ROOT / "potential.json")
    points, traces = paths(folder, learned)
    raw.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(calculate, raw, p) for p in points]
        for p, f in zip(points, tasks, strict=True):
            f.result()
            rows.append(read(raw / (p["id"] + ".json")))
    checks = assess(rows, learned)
    with (out / "paths.jsonl").open("x") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    with (out / "paths.json").open("x") as f:
        json.dump(checks, f, indent=2, allow_nan=False)
        f.write("\n")
    with (out / "traces.npz").open("xb") as f:
        np.savez_compressed(f, **traces)
    print(checks["by_region"], checks["radial_rms_eV_A"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    run(a.folder, a.raw, a.out, a.workers)
