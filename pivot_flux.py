"""Post-score test of signed flux at the frozen VRC surfaces. No empirical factor."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from flex_dynamics import digest
from flex_speed import dispatch
from flex_structure import CONV, KB, MASS, read, thermal
from pivot_fit import ROOT, load_model, save, sha
from pivot_run import Pivot, params
from pivot_vrc import MU, Surfaces, prefactor

N = 8192
SEED = 8519079


def gradient(x, offset):
    """Derivative of (C + offset * n).z with respect to all four atoms."""
    u = x[:, 2] - x[:, 1]
    v = x[:, 3] - x[:, 1]
    n = np.cross(u, v)
    area = np.linalg.norm(n, axis=1)[:, None]
    n /= area
    z = np.zeros_like(u)
    z[:, 2] = 1
    w = offset * (z - n * n[:, 2, None]) / area
    g2 = np.cross(v, w)
    g3 = np.cross(w, u)
    return np.stack([z, -g2 - g3, g2, g3], axis=1)


def velocities(rng, t, grad):
    # Sample the flux distribution exactly in mass-weighted velocity space.
    mass = np.tile(MASS, 2)[None, :, None]
    direction = grad / np.sqrt(mass)
    norm = np.linalg.norm(direction, axis=(1, 2))
    direction /= norm[:, None, None]
    z = rng.standard_normal(grad.shape)
    speed = np.sqrt(2 * rng.exponential(size=len(z)))
    z -= (np.sum(direction * z, axis=(1, 2)) + speed)[:, None, None] * direction
    v = z * np.sqrt(KB * t / (CONV * mass))
    v -= (v * mass).sum(axis=1, keepdims=True) / mass.sum()
    if np.any(np.sum(v * grad, axis=(1, 2)) >= 0):
        raise ArithmeticError("Wrong sign of pivot velocity")
    return v, norm * np.sqrt(MU)


def launch_surface(engine, p, t, d, s, n=N):
    rng = np.random.default_rng(SEED + t)
    q, _ = thermal(read(), t, n * 2, rng, energy_fn=lambda x: engine.energies(x, p, True))
    q = q @ Rotation.random(2 * n, random_state=rng).as_matrix()
    a = Surfaces(q.reshape(n, 2, 4, 3), t, lambda x: engine.energies(x, p))
    inputs = []
    for idx, r, i, j in a.signed_facets(d, s):
        xy = a.x[idx]
        xy[:, 1] += r[:, None]
        g = np.concatenate((-gradient(xy[:, 0], i * d), gradient(xy[:, 1], j * d)), axis=1)
        v, metric = velocities(rng, t, g)
        np.testing.assert_allclose(metric**2, 2 * MU / MASS[0] + d * d * a.metric2[idx], rtol=1e-11)
        e = a.energy(xy.reshape(-1, 8, 3))
        weight = prefactor(t, s) * metric * np.exp(-e / (KB * t))
        inputs.append((idx, weight, np.c_[xy.reshape(-1, 24), v.reshape(-1, 24)]))
    ids, w, x = (np.concatenate(items) for items in zip(*inputs, strict=True))
    # Evaluate every exposed facet with its actual weight, including highly
    # repulsive ones. The equilibrium integration is an independent check.
    np.testing.assert_allclose(
        np.bincount(ids, weights=w, minlength=n), a.flux(d, s, True)[1], rtol=1e-11, atol=1e-100
    )
    return ids, w, x


def summarize(idx, w, inward, outward, n=N):
    # Time reversal maps positive normal velocities to negative velocities.
    # The net reactive flux has opposite signs for the two end assignments.
    plus = (inward[:, 2] == 2).astype(float)
    minus = (outward[:, 2] == 2).astype(float)

    def aggregate(a):
        return np.bincount(idx, weights=w * a, minlength=n)

    signed = aggregate(plus - minus)
    raw = aggregate(1)
    estimate = signed.mean()
    margin = 1.959964 * signed.std(ddof=1) / np.sqrt(n)
    return {
        "shapes": n,
        "facets": len(idx),
        "one_way": raw.mean(),
        "forward_to_inner": aggregate(plus).mean(),
        "reverse_to_inner": aggregate(minus).mean(),
        "signed_k": estimate,
        "mc95": [estimate - margin, estimate + margin],
        "unresolved_bounds": [
            estimate - aggregate(outward[:, 2] <= 0).mean(),
            estimate + aggregate(inward[:, 2] <= 0).mean(),
        ],
        "guard": int((inward[:, 2] < 0).sum() + (outward[:, 2] < 0).sum()),
        "unfinished": int((inward[:, 2] == 0).sum() + (outward[:, 2] == 0).sum()),
        "signed_over_one_way": estimate / raw.mean(),
    }


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    engine = Pivot()
    p = params(load_model())
    data = read(ROOT / "vrc.json")
    if data["model_sha256"] != sha(ROOT / "model.json"):
        raise ValueError("Selected surfaces used a different model")
    rows = []
    for row in data["rows"]:
        opt = row["estimates"]["variable"]
        t = row["T_K"]
        idx, w, x = launch_surface(engine, p, t, opt["offset_A"], opt["separation_A"])
        reverse = x.copy()
        reverse[:, 24:] *= -1
        dest = out / f"flux-{t}.npz"
        if dest.exists():
            with np.load(dest, allow_pickle=False) as b:
                if not (
                    str(b["inputs"]) == digest(x)
                    and np.array_equal(w, b["weights"])
                    and np.array_equal(idx, b["index"])
                ):
                    raise ValueError("Mismatched surface samples")
                a, c = b["inward"], b["outward"]
        else:
            a, _ = dispatch(engine, x, p, True, 8192)
            c, _ = dispatch(engine, reverse, p, True, 8192)
            with dest.open("xb") as fp:
                np.savez_compressed(fp, index=idx, weights=w, inputs=digest(x), inward=a, outward=c)
        summary = summarize(idx, w, a, c)
        print(t, summary, flush=True)
        rows.append(dict(T_K=t, seed=SEED + t, inputs_sha256=digest(x), **summary))
    save(
        out / "flux.json",
        {
            "model_sha256": data["model_sha256"],
            "vrc_sha256": sha(ROOT / "vrc.json"),
            "rows": rows,
            "device": engine.device,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
