"""Post-score replay of the chosen VRC surfaces. No change to propagation."""

import argparse
from pathlib import Path

import numpy as np

from flex_dynamics import TEMPS, digest
from flex_speed import dispatch
from flex_structure import read
from pivot_fit import ROOT, load_model, save, sha
from pivot_run import RADIUS, Pivot, initial, load, params
from pivot_vrc import prefactor


class Tracker(Pivot):
    library = "pivot_track"
    width = 651

    def __init__(self):
        super().__init__()
        if hasattr(self, "src"):
            self.src = b"#define PIVOT_TRACK 1\n" + self.src


def measure(counts, y, t):
    inbound, outbound = counts.T
    net = inbound - outbound
    passed = y[:, 2] == 2
    escaped = y[:, 2] == 1
    if (
        np.any(counts < 0)
        or np.any((net < 0) | (net > 1))
        or np.any(net[passed] != 1)
        or np.any(net[escaped] != 0)
    ):
        raise ValueError("Inconsistent surface intersections")
    entered = inbound > 0
    return {
        "n": len(y),
        "entered": int(entered.sum()),
        "inward": int(inbound.sum()),
        "outward": int(outbound.sum()),
        "repeated": int((inbound > 1).sum()),
        "crossed": int(passed.sum()),
        "returned": int((entered & escaped).sum()),
        "pending": int((entered & ~(passed | escaped)).sum()),
        "entry_k": float(prefactor(t, RADIUS) * entered.mean()),
        "all_inward_k": float(prefactor(t, RADIUS) * inbound.mean()),
        "fraction_passed_given_entry": float(passed.sum() / entered.sum()),
        "counts_sha256": digest(counts),
    }


def replay(out):
    engine = Tracker()
    thermal = Pivot()
    m = load_model()
    summary = read(ROOT / "vrc.json")
    if summary["model_sha256"] != sha(ROOT / "model.json"):
        raise ValueError("Mismatched potential")
    arrays = {}
    rows = []
    for t, row in zip(TEMPS, summary["rows"], strict=True):
        if t != row["T_K"]:
            raise ValueError("Mismatched temperature")
        choice = row["estimates"]["variable"]
        d, s = choice["offset_A"], choice["separation_A"]
        x = initial(thermal, params(m), t)[0]["flex"]
        record = {"T_K": t, "offset_A": d, "separation_A": s}
        for kind in ("main", "half"):
            info, original, ids = load(ROOT, kind, t, "combined", x)
            p = np.r_[params(m, dt=info["dt_fs"]), d, s]
            y, _ = dispatch(engine, x[ids], p, True, info["batch"])
            if not np.array_equal(y[:, :6], original[:, :6]):
                raise ArithmeticError("Instrumented dynamics changed")
            counts = y[:, 6:].astype(np.int32)
            if not np.array_equal(counts, y[:, 6:]):
                raise ArithmeticError("Noninteger crossings")
            arrays[f"{kind}_{t}"] = counts
            record[kind] = measure(counts, y, t)
        half = arrays[f"half_{t}"]
        diff = arrays[f"main_{t}"][: len(half)] - half
        record["counts_changed_at_half_step"] = int(np.any(diff != 0, axis=1).sum())
        print(t, record["main"], flush=True)
        rows.append(record)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "crossings.npz").open("xb") as fp:
        np.savez_compressed(fp, **arrays)
    save(
        out / "crossings.json",
        {
            "model_sha256": summary["model_sha256"],
            "vrc_sha256": sha(ROOT / "vrc.json"),
            "device": engine.device,
            "identical_first_six_columns": True,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    replay(p.parse_args().out)
