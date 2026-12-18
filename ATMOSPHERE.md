# One second of sunlight on early Earth

[Explore the saved runs](https://mrsr.in/projects/origins/atmosphere) · [Data](evidence/planet) · [Solver](origins/planet.py) · [Sources](SOURCES.md)

The global model counts atoms in molecular and atomic populations. Each of 900 cells has a separate inventory. Only local GPU samples resolve individual positions, velocities and encounters. Storing three position and three velocity components at 64 bits each per atom across the full atmosphere would take 1.08 × 10⁴⁶ bytes.

## Results

| Assumption | Atoms | Surface pressure, bar | Primary UV dissociations in 1 s |
|---|---:|---:|---:|
| [Fixed atom count](evidence/planet/target/summary.json) | 2.25 × 10⁴⁴ | 1.0094 | 5.86 × 10³¹ |
| [Fixed pressure](evidence/planet/bar/summary.json) | 2.229 × 10⁴⁴ | 1.0000 | 5.83 × 10³¹ |
| [Replace ozone with N₂](evidence/planet/no_ozone/summary.json) | 2.25 × 10⁴⁴ | 1.0094 | 2.27 × 10³¹ |
| [No sunlight](evidence/planet/dark/summary.json) | 2.25 × 10⁴⁴ | 1.0094 | 0 |

The assumed ozone contributes about 3.59 × 10³¹ breakups in the first run. CO₂ contributes 1.90 × 10³¹. The ozone sensitivity makes the atmospheric profile a major source of uncertainty. These counts estimate known pathways. They cannot establish new bond formation or the emergence of life.

The [earlier estimate](native/results/scale.json) assumed surface composition throughout a one-bar atmosphere. Here the composition varies with height. We scale all column densities together, then calculate surface pressure as the column mass per unit area times gravity. Setting pressure instead determines the atom inventory. The exact integer target is a bookkeeping constraint. The true pressure, temperature and composition of early Earth are uncertain.

## Model

- **Environment** — The [3.9 billion year scenario](https://doi.org/10.1089/ast.2016.1519) supplies a prescribed temperature and gas profile. Near the surface the mixture is mostly nitrogen with 10% CO₂, 1.61% water vapor and trace gases. Radius is 6,371 km and gravity is 9.81 m/s². Forcing comes from an [early solar spectrum](https://doi.org/10.1088/0004-637X/757/1/95). [Archived inputs and revisions](SOURCES.md) are included.
- **Geometry** — Each column spans 0–100 km in 1 km layers. Eight daylight angles use Gauss–Legendre weights over the cosine of the solar zenith angle. The night side occupies half the area. The projected illuminated area integrates to πR². The columns are plane parallel and represent area averages. They have no geographic coordinates or lateral transport.
- **Light** — The solver recomputes direct and diffuse radiation, gas absorption and Rayleigh scattering every 0.25 s across 4,000 bins from 100 to 500 nm. The surface albedo is 0.2. For very weak absorption it integrates the light field inside the layer to avoid subtracting nearly equal fluxes.
- **Chemistry** — 21 species, 14 photolysis channels, nine collision channels for excited oxygen O(¹D) and a 110 s radiative lifetime. Channels and rates use a subset of the [Photochem data](https://github.com/Nicholaswogan/photochem_clima_data/tree/89aa8d65ec03dbbe706cefa970bed4c9fc81231d). Competing photolysis rates are held fixed per step. O(¹D) loss uses the initial bath density and a uniform source over each step. Expected event counts are rounded to integers. Every step checks cell inventories of H, C, N, O and S and rejects negative populations.
- **Scope** — This short exposure omits most secondary chemistry, optical feedback from new species outside the input gases, atmospheric motion, clouds, lightning, plasma and surface exchange. Temperature is fixed. Changing the planet or pressure rescales the input profile without solving a new climate. The results cannot be extrapolated to geological time.

## Local GPU checks

The [longer runs](TIMESCALES.md) include a 1 ps molecular trajectory and an independent one-hour stochastic model. The table below covers the original three samples.

The final sunlit column closest to overhead supplied the starting mixtures for the [Apple Silicon code](native/README.md). All three trajectories used 0.2 fs steps with eight fitted force models for H, C, N and O. Rounding leaves out species too rare for a box this small. No minimum abundance or directed collision was imposed.

| Layer | Temperature, K | Pressure, bar | Explicit atoms | Duration, fs | New contacts lasting ≥50 fs |
|---|---:|---:|---:|---:|---:|
| [0.5 km](evidence/planet/surface-gpu/summary.json) | 290.5 | 0.944 | 17,335 | 200 | 0 |
| [60.5 km](evidence/planet/upper-gpu/summary.json) | 164.4 | 1.28 × 10⁻⁵ | 17,203 | 200 | 0 |
| [0.5 km, larger box](evidence/planet/large-gpu/summary.json) | 290.5 | 0.944 | 95,000 | 100 | 0 |

[Inspect the 95,000 atoms](https://mrsr.in/projects/origins/surface) at the start and end of the larger run. The 124.04 nm cube held 39,682 N₂, 4,489 CO₂ and 723 H₂O molecules. The large run used seed 420 and sampled thermal geometries. The smaller runs used seed 419 and fixed initial geometries. All used velocities drawn at the local temperature. The viewer rounds coordinates with less than 0.01 Å error per component. Dynamics and event detection used unrounded positions.

The larger run advanced 500 steps in 75.1 s on the M3 Pro after initialization. All 501 frames were inspected. None of the three runs had a pair of different starting molecules come within 2.5 Å. The geometric screen cannot determine bond order. These short trajectories cannot establish a global reaction rate and do not feed back into the atmosphere.

### How much sunlight could a box sample?

The trajectories contain no photon absorption. A [separate calculation](evidence/planet/exposure.json) estimates the probability of at least one direct breakup **if the box were exposed** to its local light field. It recomputes the final atmospheric spectrum, adds the photolysis rates J for each parent species, then evaluates `1 − exp(−Δt Σᵢ Nᵢ Jᵢ)` for the actual numbers of molecules in the box. This assumes independent absorption events at fixed rates. It gives 3.97 × 10⁻²² for the 95,000-atom box over 100 fs and 6.49 × 10⁻¹⁸ for the upper sample over 200 fs. These are estimates for direct UV dissociation only. They do not predict the probability of forming a new bond.

## Reproduce

Install the [Python requirements](README.md#run) and run from the repository root. Use new output directories. Omit the build and the `--threads` options for NumPy only.

```sh
. .venv/bin/activate
sh native/build_sky.sh
python planet.py run runs/target --atoms 2.25e44 --threads 6
python planet.py run runs/bar --surface-bar 1 --threads 6
python planet.py run runs/no_ozone --profile no_ozone --threads 6
python planet.py run runs/dark --sun 0 --threads 6
python planet.py verify evidence/planet/target
python planet.py cell runs/target runs/surface.json --ring 8 --layer 0
python planet_checks.py runs/checks.json --threads 6
python sample_exposure.py evidence/planet/target runs/exposure.json evidence/planet/surface-gpu evidence/planet/upper-gpu evidence/planet/large-gpu --threads 6
python -m unittest discover -s tests
```

Each run stores initial and final populations in `cells.csv`, per-cell reaction counts in `events.csv`, global time steps in `history.csv` and parameters, checksums and totals in `summary.json`. The verifier replays all events against the saved endpoints. Read the counts as arbitrary-precision integers. In the default grid, ring 0 is dark and rings 1–8 run from low to high Sun. Layer 0 is centered at 0.5 km.

After the [separate GPU setup](native/README.md), use the native Python environment for the local runs.

```sh
for sample in surface upper
do
  python native/run.py build/ani-1xnr runs/gpu-$sample --cell evidence/planet/$sample.json --seed 419 --molecules 8192 --steps 1000 --dt .2
done
python native/run.py build/ani-1xnr runs/gpu-large --cell evidence/planet/surface.json --seed 420 --molecules 44894 --steps 500 --dt .2 --thermal
python native/snapshot.py runs/gpu-large runs/view.json
```

## Numerical checks

In [four timed runs per implementation](evidence/planet/checks.json) on an Apple M3 Pro, the six-thread C++ solver was 8.38× faster than NumPy by median elapsed time. Timing covers integration and balance checks, excluding setup and file I/O. Both use double precision. The largest relative difference in aggregate reaction counts was 3.4 × 10⁻¹⁶.

Changing one resolution at a time shifted total primary events by −0.0092% at 16 daylight angles, +0.00074% at eight time steps and −0.017% at 0.05 nm spacing. These comparisons check numerical sensitivity. Removing ozone had a much larger effect at −61%.
