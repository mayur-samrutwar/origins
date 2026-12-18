"""Pack only measured samples for the side-by-side spin viewer."""

import json
from pathlib import Path

import numpy as np

from encounter_report import read_track, ROOT, obj, screen, quantum, sensitivity
from encounters import PAIRS
from native.scatter import load


def orientation(left, right, key):
    """Choose the initial camera so that the first approach has little occlusion."""
    threshold = 1.15 if key == "hydrogen" else 1.55
    k = next(
        (i for i, r in enumerate(left["distance"]) if r <= threshold),
        int(np.argmin(left["distance"])),
    )
    coords = np.asarray([left["frames"][k], right["frames"][k]])
    i, j = np.triu_indices(coords.shape[1], 1)
    d = coords[:, i] - coords[:, j]
    a, t = np.meshgrid(np.linspace(-1.15, 1.15, 51), np.linspace(-1.18, 1.18, 51))
    normals = np.column_stack(
        [(np.cos(a) * np.cos(t)).ravel(), np.sin(t).ravel(), (-np.sin(a) * np.cos(t)).ravel()]
    )
    projection = (d * d).sum(axis=-1)[:, :, None] - (d @ normals.T) ** 2

    def rad(i):
        return np.where((i == 0) | ((i == 4) & (key == "methyl")), 0.34, 0.21)

    quality = projection / (rad(i) + rad(j))[None, :, None] ** 2
    score = np.minimum(quality.min(axis=(0, 1)), 2.2) + 0.18 * np.minimum(quality[:, 3], 5.0).mean(
        axis=0
    )
    index = (score - 0.12 * (a * a + t * t).ravel()).argmax()
    return k, [float(a.ravel()[index]), float(t.ravel()[index])]


def track(root, name):
    m, x, _, _, w, rows = read_track(root / "quantum" / name)
    series = dict(
        dt=m["dt_fs"],
        index=w[:, 0, 4].round(7).tolist(),
        drift=[round(r["drift_eV"] * 1000, 7) for r in rows],
        distance=np.linalg.norm(x[:, 0] - x[:, 4], axis=1).round(6).tolist(),
    )
    if not name.endswith("half"):
        series["frames"] = x.round(5).tolist()
    return series


def bath_view(folder):
    """Only observed endpoint changes and checks. Keep the scientific records unrounded."""
    results = obj(folder / "results.json")
    data = {}
    for name in ("primary", "half"):
        run = results[name]
        cells = run["channels"]
        data[name] = {
            "dt": run["dt_fs"],
            "total": sum(c["cells"] for c in cells.values()),
            "flags": sum(c["flagged_for_review"] for c in cells.values()),
            "exposed": len(run["exposures"]),
            "completed": sum(c["bracketed"] for c in cells.values()),
            "free": sum(c["detached_end"] for c in cells.values()),
            "smallest": min(
                (
                    c["min_end_excess_eV"]
                    for c in cells.values()
                    if c["min_end_excess_eV"] is not None
                ),
                default=None,
            ),
            "loss": [
                [
                    e["id"],
                    e["channel"],
                    e["gas"],
                    e["loss_vs_vacuum_eV"],
                    e["end_excess_eV"],
                    e["drift_eV"],
                ]
                for e in run["exposures"]
                if e["bracketed"]
            ],
        }
        forces = {r["id"]: r for r in obj(folder / name / "forces.json")["rows"]}
        data[name]["energies"] = [
            [
                r["id"],
                r["channel"],
                r["gas"],
                r["separation_A"],
                r["ani_mean_eV"],
                r["mp2_eV"],
                r["coupled_cluster"]["ccsd_t_eV"],
                forces[r["id"]]["ani_radial_eV_A"],
                forces[r["id"]]["mp2_radial_eV_A"],
            ]
            for r in obj(folder / name / "electronic.json")
        ]
    return data


def payload(root=ROOT, preview=False):
    data = dict(pairs={}, table=[])
    labels = ("CH₃ + O", "CH₃ + CH₃", "CH₃ + H", "CH₄ + OH")
    for key, label in zip(PAIRS, labels):
        if preview and not (root / "screen" / (key + ".npz")).exists():
            continue
        d = screen(root, key)
        data["table"].append([label, d["completed"], d["close"], d["persistent"], len(d["failed"])])
    for token, key in (("h", "hydrogen"), ("direct", "methyl"), ("cc", "methyl")):
        if preview and not (root / "quantum" / (token + "-singlet") / "summary.json").exists():
            continue
        a, b = token + "-singlet", token + "-triplet"
        m, x, v, _, _, _ = read_track(root / "quantum" / a)
        n, y, u, _, _, _ = read_track(root / "quantum" / b)
        if not (
            np.array_equal(x[0], y[0])
            and np.array_equal(v[0], u[0])
            and m["dt_fs"] == n["dt_fs"]
            and len(x) == len(y)
        ):
            raise ValueError("Different initial states, clock or duration")
        start = m.get("handoff", {}).get("time_fs", 0)
        alt = token + "-half"
        val = dict(
            left=track(root, a),
            right=track(root, b),
            result=quantum(root, a),
            control=quantum(root, b),
            elements=m["source"]["species"],
            entry=start,
        )
        _, source = load(root / "incoming", key)
        val["gas_time_s"] = float(source["time_s"][m["trial"]])
        val["start"], val["camera"] = orientation(val["left"], val["right"], key)
        if token != "direct" and (
            not preview or (root / "quantum" / alt / "summary.json").exists()
        ):
            val["half"] = track(root, alt)
        check = root / ("check-" + a + ".json")
        if check.exists():
            points = obj(check)["cases"][0]["frames"]
            if points and "ccsd_W" in points[0]:
                val["single"] = points[0]
        if not preview or (root / "screen" / (key + ".npz")).exists():
            with np.load(root / "screen" / (key + ".npz")) as p:
                trial = list(p["ids"]).index(m["trial"])
                ref = p["x"][start // 2 : int(start + m["duration_fs"]) // 2 + 1, trial]
                if not np.array_equal(x[0], ref[0]) or not np.isfinite(ref).all():
                    raise ValueError("Different force-model launch")
                val["learned"] = dict(
                    dt=2, distance=np.linalg.norm(ref[:, 0] - ref[:, 4], axis=1).round(6).tolist()
                )
        data["pairs"][token] = val
    data["wide"] = quantum(root, "h-wide")
    if not preview or (root / "quantum/h-long/summary.json").exists():
        data["long"] = quantum(root, "h-long")
        timeline = track(root, "h-long")
        del timeline["frames"]
        data["timeline"] = timeline
    if not preview or (root / "refined.json").exists():
        refined = sensitivity(root, "refined.json")[0]["channels"]
        data["fine"] = dict(
            compared=sum(r["compared"] for r in refined.values()),
            changed=sum(len(r["gained"]) + len(r["lost"]) for r in refined.values()),
            retained=sum(r["retained"] for r in refined.values()),
        )
    if not preview or (root / "parcel.json").exists():
        data["gas"] = []
        for p in obj(root / "parcel.json")["pairs"]:
            closest = next(f for f in p["frames"] if f["step"] == p["step"])
            data["gas"].append(
                [
                    " + ".join(p["reactants"]).replace("2", "₂"),
                    p["time_fs"],
                    p["minimum_A"],
                    closest["uhf"]["max_cross_W"],
                    closest["correlated"]["ccsd_W"],
                ]
            )
    bath = root.parent / "bath"
    if (bath / "results.json").exists():
        data["bath"] = bath_view(bath)
    return data


def build_encounters(dest, template, styles, web, preview=False):
    data = payload(preview=preview)
    page = template("encounters").replace(
        "/*STYLE*/", styles + web("planet.css") + web("encounters.css")
    )
    code = "const STUDY=" + json.dumps(data, allow_nan=False, separators=(",", ":")) + ";\n"
    path = dest / "encounters" / "index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace("/*CODE*/", code + web("encounters.js")))


if __name__ == "__main__":
    import argparse
    from build_site import template, web

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    build_encounters(a.dest, template, web("style.css") + web("lab.css"), web, a.preview)
