"""Find isolated local minima and mass-weighted harmonic modes with CPU autograd."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from metal import CONV, HCNO, MASS
from parcel import TEMPLATES
from validate import reference


def modes(evaluate, name):
    letters, q = TEMPLATES[name]
    sp = np.array([HCNO.index(e) for e in letters])

    def potential(x):
        e, f = evaluate(sp, x.reshape(-1, 3), 36.0)
        return e.mean(), -f.mean(0).ravel()

    result = minimize(
        potential,
        np.array(q, dtype=float).ravel(),
        jac=True,
        method="BFGS",
        options={"gtol": 1.0e-7},
    )
    if np.max(np.abs(result.jac)) > 1.0e-5 or np.linalg.norm(result.x - np.ravel(q)) > 0.2:
        raise ArithmeticError(f"{name} did not reach a nearby stationary point")
    mass = MASS[sp]
    center = result.x.reshape(-1, 3)
    center -= np.average(center, axis=0, weights=mass)
    sqrt_mass = np.repeat(np.sqrt(mass), 3)
    axes = np.eye(3)
    external = [np.tile(a, len(mass)) for a in axes]
    external += [np.cross(a, center).ravel() for a in axes]
    _, singular, right = np.linalg.svd(np.asarray(external) * sqrt_mass)
    internal = right[np.count_nonzero(singular > 1.0e-7) :].T

    def harmonic(h):
        force_constants = np.stack(
            [
                (potential(result.x + d)[1] - potential(result.x - d)[1]) / (2 * h)
                for d in h * np.eye(len(result.x))
            ]
        )
        hess = 0.5 * (force_constants + force_constants.T) / np.outer(sqrt_mass, sqrt_mass)
        eig, mode = np.linalg.eigh(internal.T @ hess @ internal)
        if eig.min() <= 0:
            raise ArithmeticError(f"{name} has an unstable vibrational mode")
        wn = np.sqrt(CONV * eig) / (2 * np.pi * 2.99792458e-5)
        return wn, (internal @ mode / sqrt_mass[:, None] / np.sqrt(eig)).T.reshape(-1, len(mass), 3)

    wn, patterns = harmonic(0.0001)
    coarse, _ = harmonic(0.0002)
    return dict(
        elements=letters,
        center_A=center.tolist(),
        patterns_A_per_sqrt_eV=patterns.tolist(),
        wavenumbers_cm_1=wn.tolist(),
        max_finite_difference_shift_cm_1=float(np.max(abs(wn - coarse))),
    )


def scan(folder):
    import torch
    import torchani as ani

    # Additional isolated compression check well outside the intended regime.
    c = ani.neurochem.Constants(str(next(folder.glob("*.params"))))
    aev = ani.AEVComputer(**c).double()
    nets = ani.neurochem.load_model_ensemble(c.species, str(folder / "train"), 8).double()
    out = {}
    with torch.no_grad():
        for atom, start in (("N", 1.10), ("O", 1.21)):
            radius = np.arange(50, 161) / 100
            xyz = torch.zeros(len(radius), 2, 3, dtype=torch.float64)
            xyz[:, 1, 0] = torch.tensor(radius)
            ids = torch.full((len(radius), 2), HCNO.index(atom), dtype=torch.long)
            values = aev((ids, xyz))
            e = (
                torch.stack([net(values).energies for net in nets]).mean(0).numpy()
                * 27.211386245988
            )
            base = np.argmin(abs(radius - start))
            out[atom + atom] = dict(
                r_A=radius.tolist(), relative_eV=(e - e[base]).tolist(), reference_A=start
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    ref = reference(args.weights)
    data = {}
    for gas in ("N2", "CO2", "H2O", "H2", "CH4", "OH", "CO", "CH3"):
        data[gas] = modes(ref, gas)
        print(gas, np.round(data[gas]["wavenumbers_cm_1"], 1), flush=True)
    (args.folder / "modes.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.folder / "compression.json").write_text(json.dumps(scan(args.weights), indent=2) + "\n")
