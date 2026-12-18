"""Post-score refinement using the next 32 Sobol draws in each scramble and midpoints."""

import argparse
import json
from pathlib import Path

from scipy.stats import qmc

from capture_surface import BASIS, COUNT, RADII, SEEDS, file_for, run, task

EXTRA = (2.725, 2.975, 3.225, 3.475, 3.725)


def more():
    for radius in (*RADII, *EXTRA):
        for group, seed in enumerate(SEEDS):
            cube = qmc.Sobol(5, scramble=True, seed=seed).random_base2(6)
            for i, u in enumerate(cube):
                if i >= COUNT or radius in EXTRA:
                    yield task(f"g{group}-{i:02d}", u.tolist(), radius, BASIS)


def pack(folder, path):
    with path.open("x") as f:
        for job in more():
            calc = json.loads(file_for(folder, job).read_text())
            if any(calc[k] != v for k, v in job.items()):
                raise ValueError("Mismatched point")
            f.write(json.dumps(calc, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.pack:
        pack(args.raw, args.pack)
    else:
        run(args.raw, list(more()), args.workers)
