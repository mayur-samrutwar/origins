"""Longer double-precision follow-up of unfinished signed-flux launches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from flex_dynamics import digest
from flex_structure import read
from pivot_fit import ROOT, load_model, save, sha
from pivot_flux import launch_surface, summarize
from pivot_run import LONG, Pivot, params


def follow(out):
    model = load_model()
    source = read(ROOT / "flux.json")
    scan = read(ROOT / "vrc.json")
    if source["model_sha256"] != sha(ROOT / "model.json") or source["vrc_sha256"] != sha(
        ROOT / "vrc.json"
    ):
        raise ValueError("Surface or model mismatch")
    solver = Pivot()
    p = params(model)
    long = params(model, duration=LONG)
    arrays = {}
    rows = []
    for ref, row in zip(source["rows"], scan["rows"], strict=True):
        t = ref["T_K"]
        opt = row["estimates"]["variable"]
        ids, w, x = launch_surface(solver, p, t, opt["offset_A"], opt["separation_A"])
        with np.load(ROOT / f"flux-{t}.npz", allow_pickle=False) as data:
            if (
                str(data["inputs"]) != digest(x)
                or not np.array_equal(w, data["weights"])
                or not np.array_equal(ids, data["index"])
            ):
                raise ValueError("Mismatch in flux draws")
            y = [data["inward"], data["outward"]]
        if any(ref[k] != v for k, v in summarize(ids, w, *y).items()):
            raise ValueError("Original flux not reproduced")
        for i, a in enumerate(y):
            pending = np.flatnonzero(a[:, 2] == 0)
            if len(pending):
                q = x[pending]
                if i:
                    q[:, 24:] *= -1
                with ThreadPoolExecutor(max_workers=4) as pool:
                    parts = np.array_split(q, min(4, len(q)))
                    a[pending] = np.concatenate(
                        list(pool.map(lambda z: solver.run(z, long, True)[0], parts))
                    )
            arrays[f"ids_{t}_{i}"] = pending
            arrays[f"out_{t}_{i}"] = a[pending]
        summ = summarize(ids, w, *y)
        print(t, summ["signed_k"], summ["unfinished"], flush=True)
        rows.append(dict(T_K=t, **summ))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "follow.npz").open("xb") as fp:
        np.savez_compressed(fp, **arrays)
    save(
        out / "follow.json",
        {"flux_sha256": sha(ROOT / "flux.json"), "duration_fs": LONG, "rows": rows},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    follow(p.parse_args().out)
