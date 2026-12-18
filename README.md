# Origins

Explore possible early Earth atmospheres, sunlight and lightning.

[**Global atmosphere**](https://mrsr.in/projects/origins/atmosphere) · [95,000 atoms on GPU](https://mrsr.in/projects/origins/surface) · [Collision lab](https://mrsr.in/projects/origins) · [Batch runs](https://mrsr.in/projects/origins/batch) · [Lightning and UV](https://mrsr.in/projects/origins/study)

## Results

- [Atmosphere](ATMOSPHERE.md) — 900 cells held **2.25 × 10⁴⁴ atoms** as species populations. One second of modeled sunlight gave 5.86 × 10³¹ molecular breakups. Removing the assumed ozone lowered that estimate by 61%.
- [GPU trajectories](ATMOSPHERE.md#local-gpu-checks) — three samples from that atmosphere, up to **95,000 individual atoms**, showed **no new bond candidates** over 100–200 fs. These windows are too short to estimate a reaction rate.
- [Three-atom benchmark](revised/evidence/replication/heldout.json) — 179 of 32,768 selected N + O₂ collisions produced NO. The [1,200 K rate](evidence/benchmarks/1200.json) was 2.98 times the laboratory estimate.

## Run

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python planet.py run runs/sky --atoms 2.25e44
```

[Methods and faster solver](ATMOSPHERE.md) · [Apple Silicon GPU](native/README.md) · [Lightning](GUIDE.md) · [Batch tests](BATCH.md) · [Sources](SOURCES.md)
