# Running Origins

[Overview](README.md) · [Experiment report](REPORT.md) · [Data sources](SOURCES.md)

## Run a collision in your browser

[Open the collision lab](https://mrsr.in/projects/origins). The browser integrates N + O₂ trajectories on one fitted potential at a time. The default #248 is a deliberately selected exchange. **Random collision** draws fresh initial conditions from the archived shock distribution and runs both time steps. The browser uses its own seeded random stream, so its seeds differ from the Python trial numbers. **Copy run link** preserves the draw and any edits.

Adjusting the energy or impact parameter keeps the oxygen molecule’s initial geometry, internal velocity and approach azimuth fixed. The impact parameter is the miss distance for a straight flight from the 6 Å launch surface. Changing the multiplicity selects the doublet, quartet or sextet surface. Edited trials do not represent an unbiased sample.

The worker uses velocity Verlet at 0.05 and 0.025 fs with a default 1,200 fs limit. Open **Gas, vibration and time limit** for the 5,000 fs extension. Both runs must pass conservation checks and agree on the oxygen partner for an exchange. The player and XYZ export show the finer run sampled every 0.5 fs plus contact onsets and the endpoint. The analysis checks every integration step. Small floating-point differences can grow in long encounters. Agreement between step sizes alone cannot validate the underlying force model.

To rebuild the static site from this checkout, run `python build_view.py` then `python build_site.py runs/site/projects/origins`. Serve `runs/site` as the web root with directory index support. The study page contains the saved lightning, UV and collision calculations. `tests/test_browser.py` compares the worker with compiled Fortran, using Node.js 22 and no npm packages.

## Run a batch

[Batch runs](https://mrsr.in/projects/origins/batch) calculates 64 to 65,536 independent N + O₂ encounters on your device. Choose the gas history, initial vibration, time limit and number of workers, then press **Run batch**. Larger samples take longer and may use significant battery power. Closing the tab stops the calculation.

- **Gas history** shows a saved neutral parcel at 5.5 mm for 1 kJ/m. The 2 μs pulse uses the [finite-pulse distribution](evidence/transfer/pulse2_input.json). The [impulsive case](evidence/inputs/shock_N_O2.json) uses the original incident distribution. Temperatures are sampled in proportion to local N + O₂ crossing opportunities integrated over pressure release. Pressure and time identify the parcel state. The collision itself is isolated.
- **Thermal levels** draws a harmonic vibrational quantum number from the thermal geometric distribution and samples a uniform phase. The level spacing is 0.197252 eV from the model's O₂ curvature and reduced mass. The energy starts at the selected level plus half a quantum. This variant leaves the incident velocity, molecular axis and transverse internal velocity unchanged for a given seed and pulse. The subsequent trajectory is classical and can lose vibrational zero-point energy.
- **Copy setup** saves the last submitted settings in a URL. A shared link fills the form without running it. Draw number `i` uses the first seed plus `i` modulo 2³², starting at zero. Reuse the seed to compare scenarios using the same random variates. Avoid overlapping seed ranges when combining independent samples. Parallel execution changes completion order only.
- **Collisions** shows energy versus impact parameter. Select a point or filter the results table to replay a seed. **Export CSV** saves both step sizes, the seed, model identifier, source state and per-step diagnostics. The solver identifier hashes the worker source and its input data. A stopped run includes only completed rows and omits the interval. Faster trials can finish first, so a partial fraction would be biased.

To repeat a batch using the same worker after building the site, run

```sh
node browser_batch.cjs runs/site/projects/origins/worker.js runs/example.csv --count 1024 --seed 20261218 --pulse 2 --levels --horizon 5000 --workers 4
```

The numeric pulse is in microseconds and the horizon is in femtoseconds. Omit `--levels` for classical vibration. See [batch validation](BATCH.md) for the larger experiments, timing protocol and native cross-checks.

## Start with a replay

Open `Origins.html` in a modern browser. Everything is embedded. No server, account, network connection or Python is required to view the study.

1. In **Bond replay**, start with #248. Choose **Contact onset**, then **Play** and **Endpoint**. Drag to rotate the three-dimensional positions. Blue is nitrogen and orange is oxygen. Subscripts distinguish atoms of the same element.
2. Switch to #1074. Compare 0.10 fs with 0.05 fs. The coarser run gives a different product and fails the repeatability test. #1461 remains unresolved through the displayed interval. #0 is a nonreactive encounter.
3. In **Lightning**, switch from an impulse to 2 μs and 5 μs at the same energy and radius. The upper plot uses the selected channel setting. The lower plot stays on the reference parcel for which full histories were saved.
4. **Young Sun** compares angular resolutions and atmospheric oxygen assumptions. **Validation** includes measured-rate comparisons, the force correction and negative controls.

The viewer reads stored numerical results. A connector marks proximity only. The endpoint verdict also requires separation, binding and convergence checks. The viewer exports rounded display frames in XYZ format. The NPZ archives contain the full saved time grids for the examples.

## Run a new simulation

Use Python 3.12. The Python environment for the gas and sunlight modules is independent of the Fortran compiler. For collision runs, install GNU Fortran and a working system linker. The tested system was arm64 macOS with Python 3.12.13 and Homebrew GCC 16.1.0. The macOS builds use `xcrun` to locate the SDK. Other platforms have not been verified.

Run these commands from this directory. New trial directories must have unused names.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python verify.py
.venv/bin/python trial.py solar runs/uv --streams 12 --zenith 60 --albedo 0.20
.venv/bin/python trial.py both runs/flash --energy 1000 --radius 5.5 --width 2
.venv/bin/python trial.py control runs/ambient
```

For molecular trajectories, compile the published, corrected and accelerated force models locally. The package does not ship executable libraries.

```sh
.venv/bin/python build.py
.venv/bin/python build_nn.py
.venv/bin/python specialize.py
.venv/bin/python correct.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python trial.py shock runs/custom --first 100000 --count 256
.venv/bin/python trial.py solar runs/sky --streams 12 --profile no_ozone --count 32
.venv/bin/python trial.py both runs/combined --width 2 --count 32 --zenith 30
```

The four source modes are unilluminated shock, column photochemistry, illuminated shock and dark ambient gas. Use `trial.py --help` for the argument list. Energy is effective mechanical joules per meter, radius is millimeters, duration is microseconds, zenith is degrees, and molecular times are femtoseconds. A count of zero requests only the environmental calculation. The default collision channel is N + O₂ for a shock and O + N₂ for sunlight. Choose `--channel O_N2` to test the other pair in a shock. Solar-only runs support two, four, eight and twelve diffuse streams. The combined parcel uses the two-stream reference atmosphere.

The CLI uses corrected accelerated forces, full precision, two grids per draw and no product selection. `--reference` uses the same corrected energy model without the speed optimizations. The fresh shock runner uses 961 time samples and a Radau solver. The original reference distribution was frozen with 241 samples and BDF. For an exact replay of an archived state, use the stored sampling law as in `tests/test_numerics.py` or use the archive. The same index under a different sampling law can have a different temperature.

## Reproduce the study

```sh
.venv/bin/python reproduce.py runs/field-check
.venv/bin/python -m pip install -r requirements-quantum.txt
.venv/bin/python reproduce.py runs/full-study --all
```

The shorter run rebuilds the atmosphere, gas, sensitivities, force checks and timings. The full run also repeats the original and corrected collision campaigns, experimental comparisons, frozen-fragment calculations, independent approach energies and HTML export. It uses up to five worker processes for trajectory batches and three for electronic calculations. Allow several GB of available RAM and time for over a hundred thousand trajectories. The PySCF environment may be separate via `--quantum-python /path/to/python`. Use a fresh directory for each reproduction. The archived aborted solver attempts are historical diagnostics and are intentionally outside the rerun pipeline. Wall times and chaotic trajectory classifications may vary across machines and compilers.

## Where to find the evidence

| Path | Contents |
| --- | --- |
| [revised/evidence/summary.json](revised/evidence/summary.json) | Corrected counts, energy checks and rate comparisons |
| [revised/evidence/products.csv](revised/evidence/products.csv) | All four-grid exchanges with two basis sets and partner agreement |
| [revised/evidence/refine](revised/evidence/refine) | Step-size audit, cutoff extension and reaction-flux quadrature |
| [revised/evidence/replication](revised/evidence/replication) | Independent runs, delayed cases, vibration sensitivity and continued trajectories |
| [revised/evidence/examples](revised/evidence/examples) | Saved N + O₂ coordinates, endpoint velocities, energy and metadata |
| [evidence/transfer/results.csv](evidence/transfer/results.csv) | Slower flash and alternate radiation conditions |
| [evidence/approach](evidence/approach) | Multiconfigurational electronic checks along two incoming trajectories |
| [evidence/benchmarks](evidence/benchmarks) | Isothermal comparison with published rates |
| [evidence/flash](evidence/flash) and [evidence/pulses](evidence/pulses) | Parcel histories, reference controls and 49 deposition scenarios |
| [evidence/sun](evidence/sun) | Column sources, photon budgets and resolution tests |
| [evidence/derivative_scan.csv](evidence/derivative_scan.csv) | Before and after the doublet gradient correction |
| [inputs](inputs) | Versioned numerical inputs and upstream license files |
| [SOURCES.md](SOURCES.md) | Data provenance, reference papers, units and redistribution notes |

Use **revised/evidence** for corrected N + O₂ counts. The same-named N + O₂ results directly under **evidence** preserve the original gradient for comparison. The O + N₂ surfaces were unaffected. Scripts that write `evidence` directly are research stages. Use `reproduce.py` or `trial.py` for isolated work.

To load a saved encounter without allowing pickled objects, run the following from Python.

```python
import json
import numpy as np
with np.load('revised/evidence/examples/shock_N_O2_248_0.05.npz', allow_pickle=False) as d:
    m = json.loads(str(d['meta']))
    times_fs = np.arange(len(d['xyz_A'])) * m['dt_fs']
    distance = np.linalg.norm(d['xyz_A'][:, 2] - d['xyz_A'][:, m['partner']], axis=1)
    print(m['group'], m['number'], times_fs[-1], distance[-1])
```

The project has no scheduler or telemetry. A local run ends when the command exits.
