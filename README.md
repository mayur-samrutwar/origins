# Origins

Explore possible early Earth atmospheres, sunlight and lightning.

[**Molecular encounters**](https://mrsr.in/projects/origins/encounters) · [One hour](https://mrsr.in/projects/origins/time) · [GPU trajectory](https://mrsr.in/projects/origins/long) · [Atmosphere](https://mrsr.in/projects/origins/atmosphere) · [Collision lab](https://mrsr.in/projects/origins)

## Results

- [Methyl capture and VRC-TST](PIVOT.md) — Direct trajectories were 19–30% below the experimental fit. One-way VRC-TST was 18–28% above it.
- [Quantum forces](FORCES.md) — The new interaction model passed three tests on fresh collision geometries. Predicted capture rates were still 26–37% low.
- [Flexible methyl collisions](FLEXIBLE.md) — The larger basis raised the predicted capture rate. The flexible model was still 37–46% low and failed both quantum accuracy checks.
- [Methyl orientation](CAPTURE.md) — The temperature trend improved, but all 11 rates were too low. A separate [helium test](HELIUM.md) tracked energy transfer in 147,456 collisions.
- [Ethane benchmark](ETHANE.md) — The unfitted model overpredicted all 11 helium measurements by 11–49%. **One** prediction fell within the reported error band.
- [Gas cooling](BATH.md) — 512 gas samples around two selected incoming pairs. **No stabilization confirmed.** The learned potential missed the sign of one interaction energy.
- [Electronic checks](ENCOUNTERS.md) — The gas model supplied reactants for 2,048 independent encounters. Two selected singlet trajectories showed transient C–H and C–C bonding. Both matched triplets stayed apart. No stable product was established.
- [Molecular dynamics](TIMESCALES.md#molecular-dynamics) — 138,681 atoms moved together for 1 ps. Eight pairs of starting molecules came within 2.5 Å. **No new bond candidates appeared.** A separate 20 fs test reached one million atoms.
- [Gas kinetics](TIMESCALES.md#stochastic-gas-chemistry) — 32 one-hour runs in 1 nL of modeled sunlit gas ended with 71–99 ethane molecules. Dark and methane-free controls gave zero ethane. The network already includes this pathway.
- [Atmosphere](ATMOSPHERE.md) — 900 cells held 2.25 × 10⁴⁴ atoms as species counts. One second of modeled sunlight gave 5.86 × 10³¹ molecular breakups.

[Three-atom validation](evidence/benchmarks/1200.json) gave a rate 2.98 times the laboratory estimate at 1,200 K.

## Run

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python long_time.py run runs/hour --seconds 3600
```

[Methods and controls](TIMESCALES.md) · [Apple Silicon GPU](native/README.md) · [Lightning](GUIDE.md) · [Batch tests](BATCH.md) · [Sources](SOURCES.md)
