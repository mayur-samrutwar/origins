"""Compare every GPU network against TorchANI CPU double-precision autograd."""

import argparse
import json
from pathlib import Path

import numpy as np

from metal import HCNO, Engine


def reference(folder):
    import torch
    import torchani as ani

    torch.set_num_threads(2)
    c = ani.neurochem.Constants(str(next(folder.glob("*.params"))))
    aev = ani.AEVComputer(**c).double()
    nets = ani.neurochem.load_model_ensemble(c.species, str(folder / "train"), 8).double()

    def evaluate(species, x, box):
        xyz = torch.tensor(x[None], dtype=torch.float64, requires_grad=True)
        pbc = torch.ones(3, dtype=torch.bool)
        cell = torch.eye(3, dtype=torch.double) * box
        features = aev((torch.tensor(species[None], dtype=torch.long), xyz), cell=cell, pbc=pbc)
        E = torch.stack([net(features).energies[0] for net in nets]) * 27.211386245988
        f = torch.stack([-torch.autograd.grad(y, xyz, retain_graph=True)[0][0] for y in E])
        return E.detach().numpy(), f.detach().numpy()

    return evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    ref = reference(args.weights)
    box = 36.0
    cases = []
    templates = [
        ("NN", [[0, 0, 0], [1.1, 0, 0]]),
        ("OCO", [[-1.175, 0, 0], [0, 0, 0], [1.17, 0, 0]]),
        ("HOH", [[0.97, 0, 0], [0, 0, 0], [-0.255, 0.93, 0.04]]),
        (
            "CHHHH",
            [
                [0, 0, 0],
                [0.63, 0.63, 0.63],
                [-0.63, -0.63, 0.63],
                [0.63, -0.63, -0.63],
                [-0.63, 0.63, -0.63],
            ],
        ),
        (
            "NNCOOHOH",
            [
                [0, 0, 0],
                [1.1, 0, 0],
                [3.96, 1.0, 0.2],
                [4.22, -0.15, 0.18],
                [3.7, 2.15, 0.22],
                [1.25, 3.1, 0.5],
                [1.12, 3.99, 0.7],
                [0.31, 4.2, 0.26],
            ],
        ),
    ]
    rng = np.random.default_rng(13)
    for name, xyz in templates:
        ids = np.array([HCNO.index(e) for e in name])
        order = ids.argsort(kind="stable")
        sp = ids[order]
        pos = np.array(xyz)[order]
        err = []
        fr = []
        net = []
        torques = []
        with Engine(args.weights, sp, box) as eng:
            for k in range(5):
                rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                x = (pos + rng.normal(0, 0.017, pos.shape)) @ rot
                cpu_e, cpu_f = ref(sp, x, box)
                e, f, _ = eng.evaluate((x + 0.1) % box, always=(k == 1))
                err.append(float(abs(cpu_e - e).max()))
                fr.append(float(abs(cpu_f - f).max()))
                net.append(float(abs(f.sum(axis=1)).max()))
                torques.append(float(abs(np.cross(x, f).sum(axis=1)).max()))
        item = dict(
            case=name,
            energy_eV=max(err),
            force_eV_A=max(fr),
            net_force=max(net),
            torque=max(torques),
        )
        cases.append(item)
        print(item, flush=True)
    result = dict(device=eng.device, models=8, geometries=25, cases=cases)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    if any(
        r["energy_eV"] > 5.0e-4
        or r["force_eV_A"] > 0.002
        or r["net_force"] > 1.0e-8
        or r["torque"] > 0.002
        for r in cases
    ):
        raise ArithmeticError("GPU did not meet the parity gate")


if __name__ == "__main__":
    main()
