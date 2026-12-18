# How much energy can helium carry away?

**Rotation alone removed less energy than the statistical cooling model assumes.** Across nine cases, the simulated rate of a single collision removing the specified energy was 18–84% of the Stage 1 estimate. Neither model directly measures how much a real, vibrating ethane molecule can transfer. We kept this test separate from the [methyl association rates](CAPTURE.md).

[Protocol](evidence/helium/protocol.md) · [Results](evidence/helium/transfer.csv) · [Numerical checks](evidence/helium/transfer.json) · [Trajectory records](evidence/helium)

## One-collision removal coefficients

Each cell gives the rigid-rotor calculation followed by the statistical model in 10⁻¹¹ cm³ molecule⁻¹ s⁻¹. Multiplying by helium number density gives an event frequency per energized complex. These coefficients refer to helium collisions with an existing complex. They cannot be compared directly with the methyl recombination coefficient.

| Bath | Remove 10.54 meV | Remove 30.38 meV | Remove 60.13 meV |
|---|---:|---:|---:|
| 305 K | 23.41 / 43.13 | 12.91 / 38.24 | 5.86 / 32.24 |
| 515 K | 33.52 / 44.12 | 19.37 / 39.31 | 11.08 / 33.32 |
| 715 K | 37.31 / 44.18 | 22.83 / 39.50 | 14.05 / 33.62 |

Each case uses 16,384 independent draws. All nine statistical predictions lie above the corresponding pointwise 95% Wilson sampling intervals, even counting every unresolved trajectory as a crossing. These intervals quantify sampling only. They omit electronic, interpolation and physical model uncertainty.

## How the calculation works

1. Use the archived [ethane geometry](evidence/ethane/molecules/C2H6.json) to compute interaction energies at 595 helium positions. Frozen-core MP2/aug-cc-pVDZ uses [density fitting](https://pyscf.org/user/df.html) for both the Hartree–Fock and correlation terms. PySCF generated the helium auxiliary basis for the Hartree–Fock step when the named set was unavailable. Counterpoise uses both fragments in the full dimer basis. The zero is at 20 Å.
2. For unit direction (x, y, z) in the body frame, define d = x³ − 3xy². Fit asinh(V / 5 meV) at each radius using the 19 monomials zᵖdᑫ with p + 3q ≤ 12 and p + q even. They respect the threefold rotation, reflection and inversion symmetries. Spline the coefficients in radius. Taper to zero from 8.5 to 10 Å and differentiate the same expression for both force and torque. No measured rates enter the interpolation.
3. Draw relative motion from the Maxwell **flux** distribution with uniform impact area out to 10 Å. Draw rotor angular momenta using the harmonic state counts at each chosen excess energy and the same energy bins as Stage 1. The remaining vibrational energy cannot transfer in the rigid model. Hold off breakup during this isolated collision, as in the original one-collision operator.
4. Propagate the relative position, velocity and angular momentum by a symmetric kick, free motion and kick. The free rotation uses the exact symmetric-top solution. Translational and rotational energy can flow in either direction. Count a crossing when the decrease in rotational energy exceeds the initial excess energy. Multiply its probability by the sampled disk area and mean relative speed. The comparison multiplies the Stage 1 encounter coefficient by its probability of cooling below threshold in one collision.

## Reliability

- **Interaction surface.** [64 excluded points](evidence/helium/interpolation.json) gave a median absolute interpolation error of 0.022 meV, an RMS error of 3.18 meV and a worst error of 20.44 meV. For the 57 points below 200 meV, the maximum error was 2.92 meV. Four [conventional MP2 checks](evidence/helium/direct.jsonl) differed by up to 0.172 meV from the density-fitted interaction. The smallest sampled trajectory distance was 2.157 Å, close to the 2.15 Å inner limit.
- **Duration.** Of 147,456 trajectories, 147,451 exited within 12 ps. The five remaining paths exited by 20.44 ps in a [separate replay](evidence/helium/followup.json). None crossed. The table preserves the 12 ps cutoff and the CSV includes both bounds.
- **Precision.** The primary 0.5 fs double-precision CPU run counted 5,395 crossings. Halving the step changed one classification and reduced peak energy drift from 0.00116 to 0.00025 meV. Metal at 0.5 fs disagreed on two classifications and had 0.567 meV peak drift. Both ambiguous paths were replayed at 0.125 and 0.0625 fs. Those finer runs agree with the 0.25 fs labels. The total count mixes nine sampling distributions and has no interpretation as an atmospheric yield.
- **Acceleration.** On a [fresh numerical check](evidence/helium/hybrid.json), Metal handled 18,432 starts. The CPU rechecked 43 near the threshold, close to the inner boundary, with excess drift or without a resolved exit. All labels matched a full 0.25 fs CPU replay. The raw GPU labels also matched on this particular sample. The two methods left the same single trajectory unresolved. This is a finite check, with no guarantee of agreement for new initial conditions.

**Matched timing.** With both backends at 0.5 fs and all 43 CPU rechecks included, the [three paired trials](evidence/helium/timing.json) took a median of 0.201 s on the M3 Pro GPU with CPU checks and 3.375 s on one CPU thread. That is a 16.8× speedup on 18,432 starts. Both backends produced the same crossing, non-crossing and timeout labels. The timing includes dispatch and output classification after warm-up. It excludes input generation and quantum chemistry. This comparison measures classification throughput for this kernel only.

The [recheck rule](helium_hybrid.py) selects paths within 1 meV of the threshold, above 0.1 meV absolute energy drift, closer than 2.25 Å or unresolved. On the original sample, it selected 401 paths including both disagreements. That check is retrospective.

## Reproduce

Run from the repository root with Python 3.12, the [quantum dependencies](requirements-quantum.txt) and Clang. The archived scores and CPU tests work without a GPU. Regenerating the Metal outputs requires a Mac with Metal. The native kernel is compiled from [the same source](native/helium_kernel.h) for both precisions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
sh native/build_helium.sh
python -m unittest discover -s tests -p 'test_helium.py' -v
python helium_compare.py runs/helium-score
python helium_run.py runs/helium --run reference half --workers 2
python helium_run.py runs/helium --run metal
python helium_compare.py runs/helium-replay --data runs/helium
python helium_hybrid.py runs/helium
python helium_timing.py runs/helium/timing.json
```

Recompute energies separately with `python helium_points.py runs/positions`, then `python helium_points.py runs/positions --pack runs/points.jsonl`. Use a different folder and add `--direct` to both commands for conventional MP2. The [interpolation checks](helium_surface.py) and [follow-up](helium_followup.py) expose `audit()` and `followup()` for in-memory recomputation from archived inputs. The simulation reads the archived potential data.

Each compressed array contains `meta` with seed, input hash, column names and solver settings, and `values` with one row per incoming sample in original order. Columns are rotational energy change (eV), total energy drift (eV), angular momentum magnitude drift (u Å²/fs), closest distance (Å), steps and status. Status 1 is exit, 0 is timeout and −1 indicates leaving the inner grid. The archives store trajectory summaries and deterministic launch rules. Intermediate coordinates are not retained.
