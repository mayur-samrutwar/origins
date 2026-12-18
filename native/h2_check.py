"""Compare the dynamic H2 model to the electronic reference used to prepare H2."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from hydrogen import sample_radius
from parcel import atmosphere


def evaluate(weights):
    import torch
    import torchani as ani

    torch.set_num_threads(2)
    table = json.loads((Path(__file__).parent / "inputs/h2.json").read_text())
    r = np.array(table["distance_A"])
    energy = np.array(table["energy_Eh"]) * 27.211386245988
    energy -= energy[np.argmin(abs(r - 0.74))]
    ref = CubicSpline(r, energy)
    select = (r >= 0.48) & (r <= 1.8)
    r = r[select]
    settings = ani.neurochem.Constants(str(next(weights.glob("*.params"))))
    features = ani.AEVComputer(**settings).double()
    nets = ani.neurochem.load_model_ensemble(settings.species, str(weights / "train"), 8).double()
    xyz = torch.zeros(len(r), 2, 3, dtype=torch.float64)
    xyz[:, 1, 0] = torch.tensor(r)
    xyz.requires_grad_()
    aev = features((torch.zeros(len(r), 2, dtype=torch.long), xyz))
    energies = torch.stack([net(aev).energies for net in nets]) * 27.211386245988
    force = np.array(
        [
            -torch.autograd.grad(e.sum(), xyz, retain_graph=True)[0][:, 1, 0].numpy()
            for e in energies
        ]
    )
    e = energies.detach().numpy()
    e = e - e[:, [np.argmin(abs(r - 0.74))]]
    temp = atmosphere("hydrogen")["temperature_K"]
    quantiles = [0.0001, 0.01, 0.05, 0.50, 0.95, 0.99, 0.9999]
    dist = sample_radius(quantiles, temp, table)
    pred = CubicSpline(r, e.mean(axis=0))
    f = CubicSpline(r, force.mean(axis=0))
    return dict(
        temperature_K=temp,
        energy_zero_A=0.74,
        quantiles=quantiles,
        r_A=dist.tolist(),
        fci_eV=ref(dist).tolist(),
        ani_eV=pred(dist).tolist(),
        delta_eV=(pred(dist) - ref(dist)).tolist(),
        delta_force_eV_A=(f(dist) + ref(dist, 1)).tolist(),
        sigma_force_eV_A=CubicSpline(r, force.std(axis=0))(dist).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = evaluate(args.weights)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    for name in ("r_A", "delta_eV", "delta_force_eV_A"):
        print(name, np.round(data[name], 5))
