# From individual atoms to an hour of chemistry

[GPU frames](https://mrsr.in/projects/origins/long) · [One-hour results](https://mrsr.in/projects/origins/time) · [Data](evidence/long)

The baseline calculations use the [near-surface gas](ATMOSPHERE.md) at 0.5 km, 290.5 K and about 0.944 bar. The GPU follows individual atoms. A separate stochastic model follows populations of known species. The two share environmental inputs. An hour in the stochastic model gives no information about the precise path of any atom.

The [encounter study](ENCOUNTERS.md) checks the original close pairs and uses the one-hour population history to draw fresh incoming pairs. The electronic trajectories start from saved coordinates and velocities. They do not alter the hour-long calculation.

## Molecular dynamics

The new [trajectory](evidence/long/parcel/summary.json) follows 65,536 molecules together in one 140.71 nm periodic cube. With 138,681 atoms, 5,000 steps of 0.2 fs span 1 ps. The [previous trajectory](evidence/planet/large-gpu/summary.json) followed 95,000 atoms for 0.1 ps. Both use seed 420, the same source gas, thermal preparation and all eight members of [ANI-1xnr](https://www.nature.com/articles/s41557-023-01427-3). Increasing the box changes the initial draw. All atoms move without restraints or a thermostat. Photons are absent from these trajectories.

Eight distinct pairs of starting molecules approached within 2.5 Å. No new contact met the entry criterion. All 5,001 frames passed the short-distance guard. The largest absolute energy drift was 2.27 × 10⁻⁷ eV per atom, about six parts per million of the initial kinetic energy. The largest force disagreement between the eight networks, measured as a vector standard deviation, was 0.161 eV/Å. Small energy drift tests the integrator only. Network uncertainty remains.

The [viewer](https://mrsr.in/projects/origins/long) shows the real initial and final frames, rounded for display within 0.011 Å per coordinate. No interpolated trajectory is shown. The recorded elapsed time includes other checks sharing the GPU. Use the matched 95,000-atom replay for the timing comparison.

The [larger capacity test](evidence/long/million/summary.json) uses 1,000,000 atoms and 100 steps of 0.2 fs. That is a separate **20 fs** trajectory. Its initial population of 417,700 N₂, 47,257 CO₂, 7,608 H₂O and one CH₄ follows the same largest-remainder allocation. There is no minimum count. This short test cannot detect contacts that persist for 50 fs.

### Timestep sensitivity

Three 1 ps runs used identical initial coordinates and velocities for 1,083 atoms. The [endpoint comparison](evidence/long/timestep.json) uses the Euclidean distance per atom between unwrapped final positions. Full-precision arrays are included in the three run folders. The smaller box had no intermolecular contacts within 2.5 Å. This test measures numerical convergence for that gas sample and cannot bound errors in reactive encounters.

| Timestep | Peak absolute energy drift (eV per atom) | RMS distance to next finer run (Å) | Maximum distance (Å) |
| --- | ---: | ---: | ---: |
| [0.20 fs](evidence/long/coarse) | 1.10 × 10⁻⁶ | 0.00154 | 0.0253 |
| [0.10 fs](evidence/long/fine) | 2.77 × 10⁻⁷ | 0.000391 | 0.00723 |
| [0.05 fs](evidence/long/quarter) | 7.95 × 10⁻⁸ | — | — |

Run `python native/timestep.py evidence/long/coarse evidence/long/fine evidence/long/quarter` to verify the state hashes and recalculate the distances without a GPU.

### Acceleration and checks

- A single periodic neighbor list covers the entire volume. The engine divides neural network rows into blocks and reuses GPU memory. Forces across block boundaries are included before advancing time. The [neighbor buffer](https://docs.lammps.org/stable/neigh_modify.html) and the 5.2 Å radial cutoff are unchanged.
- An isolated nitrogen pair has one radial environment. At startup the optional cache evaluates all 1,048,576 binary32 distances from 1.0390625 Å inclusive to 1.1640625 Å exclusive through the original networks. The key is the GPU's exact binary32 radius. The cache stores each energy and the radial gradient contributions before the direction-dependent reduction. A startup check verifies that the omitted 16 lanes vanish. There is no interpolation. The cache takes 544 MiB for eight models. Any third neighbor inside the cutoff or radius outside the safe interior goes through the ordinary evaluation. Eligibility is recomputed every step.
- The [replay](evidence/long/metal.json) exactly matched the old 95,000-atom initial and final state hashes, saved trace and event history on this M3 Pro. Integration took 45.0 s versus the archived 75.1 s. The new setup took a further 3.1 s. These are individual timings. Seven separate tests moved neighboring atoms across the cutoff, with zero observed force or energy difference between cached and uncompressed calculations. [TorchANI in double precision](evidence/long/autograd.json) provides an independent numerical check. Different hardware or compiler versions can change rounding.
- For the first and last frames of the 138,681-atom run, the full calculation with no symmetry or cache produced identical energies, forces and contact lists to the accelerated one. The full final force matched the stored checkpoint exactly.
- The [published restart files](evidence/long/parcel) contain positions, velocities, the current force, energy baseline, running statistics and the full active contact history. Restarting at step 2,750 and running to 3,000 reproduced the uninterrupted arrays, trace and monitor exactly. Retain the entire run directory. A restart writes to a fresh directory and repeats no step.
- These tests check implementation fidelity. The [fitted potential has known limits](native/README.md), particularly for dilute, excited or strongly compressed gas. A geometric contact cannot establish chemical bond order.

## Stochastic gas chemistry

One representative [one-hour run](evidence/long/hour/summary.json) started with 49,781,939,310,443 atoms as species counts in 1 nL. It sampled 21,837 known events including 7,613 primary photolyses. A [matched dark run](evidence/long/dark/summary.json) sampled zero.

### What can happen in a small box?

The stochastic model can start with the species counts and volumes from both GPU runs. At fixed light and temperature the gas has a constant total rate λ until its first event. The chance of at least one listed reaction by time t is 1 − exp(−λt). These probabilities include photon absorption that breaks a molecule. They do not measure the chance of a new bond.

| Starting gas | Initial rate per second | Chance of any event in an hour | Events in one sampled hour |
| --- | ---: | ---: | ---: |
| [138,681 atoms](evidence/long/small/summary.json) | 5.79 × 10⁻⁹ | 0.00208% | 0 |
| [1,000,000 atoms](evidence/long/million-clock/summary.json) | 4.17 × 10⁻⁸ | 0.0150% | 0 |
| [1 nL](evidence/long/hour/summary.json) | 2.084 | ≈100% | 21,837 |

Even a million atoms give very little exposure to these rare channels at this altitude. The different methane inventories matter too. The smallest sample has no methane, the next has one molecule and the 1 nL example has 38,818,072.

### Sunlight and controls

The table shows medians over 32 starts per condition. Brackets give the observed minimum and maximum for final ethane molecules. Molecules initially drawn from the gas already contain bonds. Numbers in this table are simulated species counts.

| One hour, 100 µm cube | UV breakups | Formaldehyde left | Ethane left |
|---|---:|---:|---:|
| [Steady light](evidence/long/ensemble/sunlit.json) | 7,579 | 280 | 83 [71–99] |
| [Dark](evidence/long/ensemble/dark.json) | 0 | 0 | 0 [0–0] |
| [Locally replace CH₄ with N₂](evidence/long/ensemble/no_local_methane.json) | 7,627 | 0 | 0 [0–0] |
| [Sun 66° from overhead](evidence/long/ensemble/low_sun.json) | 1,902.5 | 85 | 37.5 [27–55] |
| [No ozone in profile](evidence/long/ensemble/no_ozone.json) | 7,614.5 | 285 | 81.5 [59–100] |
| [Halve spectral spacing](evidence/long/ensemble/fine.json) | 7,577 | 276.5 | 83.5 [66–101] |

UV splits water, producing OH that can react with the assumed methane. The [reaction file](inputs/photo/zahnle_earth.yaml#L1587) already includes methyl association to ethane. The model predicts how often listed reactions occur. This cannot demonstrate a new pathway, an atomistic observation of bond formation, or life. Changing the cube side to [50 µm](evidence/long/ensemble/width_50.json) or [200 µm](evidence/long/ensemble/width_200.json) gave median final ethane counts of 8.5 and 662.5. Finite volumes can lose rare species entirely.

### What sets the clock

1. The initial atmosphere supplies the temperature, number density, molecular fractions and local light field. The default ring has the Sun 11.4° from overhead. The gas draw is multinomial at fixed total particle count. The 32 trials use even initial seeds from 420 to 482, with the next integer as the clock seed. Controls reuse the same seeds. Removing methane changes only the local population. The light field remains the same.
2. The [Photochem data](https://github.com/Nicholaswogan/photochem_clima_data/tree/89aa8d65ec03dbbe706cefa970bed4c9fc81231d) provide the H, C, N, O and S gas reactions and spectroscopic inputs. The [solver](origins/kinetics.py) includes 91 species, 588 reversible thermal pairs with nonzero rates, 88 photon channels and one radiative relaxation. Forward rates use the supplied modified Arrhenius parameters. Pressure-dependent reactions use Lindemann falloff with fixed background density. Reverse rates use the one-bar standard state, [Shomate thermochemistry](https://cantera.org/stable/python/thermo.html#cantera.ShomatePoly2) and concentration units of molecules/cm³. [Rate conventions](https://github.com/Nicholaswogan/photochem/blob/main/src/photochem_eqns.f90) and [source hashes](inputs/catalog.json) are available. The thin local gas sample uses the original clear-sky atmospheric radiation field, with additional photolysis data for trace molecules and products.
3. The [Gillespie direct method](https://doi.org/10.1021/j100540a008) draws an exponential waiting time from the sum of propensities, then selects a channel proportionally. A repeated reactant contributes a falling factorial, so a molecule cannot collide with itself. No event is inserted when the next waiting time exceeds the window. The native implementation updates only affected propensities using a binary sum tree. The NumPy implementation independently recomputes all rates on every event.
4. In the [benchmark](evidence/long/ensemble/benchmark.json), both paths selected the same 21,837 events, with maximum relative waiting-time difference below 2 × 10⁻¹⁵. The median speed ratio over four runs per path was about 10×, excluding setup and file I/O. Cantera evaluated the same thermal data independently and agreed within 1.5 × 10⁻¹³ relative error. The verifier reads each event in order and checks available reactants, time, totals and elemental conservation.

**Physical limits.** These are idealized gas experiments. Temperature and light are fixed, and the sample stays well mixed. Photons enter through prescribed rates. There is no spatial diffusion, gas exchange, lightning, cloud feedback, condensation or mineral surface. The models omit chemistry outside the supplied channels. [Near-UV water data](https://doi.org/10.3847/1538-4357/ab9363), the early atmosphere, reaction coefficients and initial methane are uncertain. The range across random seeds covers sampling variation alone. Agreement between two implementations cannot validate these assumptions.

## Reproduce

Use the [root environment](README.md#run) for the chemical clock. Choose fresh output directories. Omit the build and the `--native` flag for the NumPy path. The comparison script needs both paths.

```sh
. .venv/bin/activate
sh native/build_jump.sh
python long_time.py run runs/hour --seconds 3600 --side-um 100 --seed 420 --native
python long_time.py run runs/dark --dark --native
python long_time.py run runs/small --sample evidence/long/parcel/summary.json --native
python long_time.py run runs/million-clock --sample evidence/long/million/summary.json --native
python long_time.py verify evidence/long/hour
python time_checks.py runs/ensemble
```

Use the [native environment and weights](native/README.md#reproduce) on Apple Silicon for trajectories. The last command continues the published 1 ps checkpoint to a total of 2 ps. It can run independently of the preceding trajectories. Restarting requires the same device type and model weights. To continue your own run, replace `evidence/long/parcel` with its output directory.

```sh
sh native/build.sh
python native/run.py build/ani-1xnr runs/parcel --cell evidence/planet/surface.json --seed 420 --molecules 65536 --steps 5000 --dt .2 --thermal --memo --checkpoint 250
python native/run.py build/ani-1xnr runs/million --cell evidence/planet/surface.json --seed 420 --molecules 472566 --steps 100 --dt .2 --thermal --memo --tile 4096
python native/run.py build/ani-1xnr runs/replay --cell evidence/planet/surface.json --seed 420 --molecules 44894 --steps 500 --dt .2 --thermal --memo
python native/long_check.py build/ani-1xnr runs/checks.json --replay runs/replay --endpoints evidence/long/parcel
python native/run.py build/ani-1xnr runs/coarse --cell evidence/planet/surface.json --seed 420 --molecules 512 --steps 5000 --dt .2 --thermal --memo
python native/run.py build/ani-1xnr runs/fine --cell evidence/planet/surface.json --seed 420 --molecules 512 --steps 10000 --dt .1 --thermal --memo
python native/run.py build/ani-1xnr runs/quarter --cell evidence/planet/surface.json --seed 420 --molecules 512 --steps 20000 --dt .05 --thermal --memo
python native/timestep.py runs/coarse runs/fine runs/quarter
python native/run.py build/ani-1xnr runs/extended --resume evidence/long/parcel --steps 10000 --checkpoint 250
```
