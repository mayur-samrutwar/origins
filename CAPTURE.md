# Does methyl orientation explain the ethane rate error?

**The fixed Stage 2 model predicts the right direction of temperature change, but less accurately predicts the rates.** All 11 helium predictions came in low. None fell inside the supplied experimental error bands. We retained the original simulator and archived the new calculation separately.

[Protocol commit](https://github.com/mayur-samrutwar/origins/commit/92d7d165fc315e36b17ddc06e53bcf2c5ed86dd7) · [First grid](evidence/capture/results.json) · [Pressure table](evidence/capture/pressure.csv) · [Methods](evidence/capture/methods.md) · [Helium collisions](HELIUM.md)

![High-pressure limit, finite-pressure measurements and single-collision cooling](evidence/capture/benchmark.png)

**The most useful result is a limit on what cooling can fix.** At 305 K, the refined model's maximum possible coefficient is 2.18 × 10⁻¹¹ cm³ molecule⁻¹ s⁻¹, even if every captured pair stabilizes. The lowest experimental band starts at 4.29 × 10⁻¹¹. All three measurements there and the 515 K point at 10.2 Torr lie entirely above the respective model ceilings. Improving gas cooling alone cannot explain those four measurements within this model.

| Comparison | Stage 1 | Stage 2 fixed | Stage 2 refined |
|---|---:|---:|---:|
| High-pressure temperature exponent, measured fit −0.37 | +0.167 | −0.072 | −0.064 |
| High-pressure geometric mean fold error | 1.49× | 2.31× | 2.33× |
| Geometric mean fold error over 11 helium measurements | 1.27× | 1.80× | 1.81× |
| Predictions within supplied bands | 1/11 | 0/11 | 0/11 |

The exponent uses the ratio of limiting rates at 292 and 714 K. The denominator of each fold error is the reference coefficient, with errors below unity inverted before taking the geometric mean.

## What changed

[Stage 1](ETHANE.md) assumed an isotropic attraction. Stage 2 calculated electronic interaction energies at 128 orientations and 11 carbon separations. For each energy, the model finds the spherical surface with the smallest total inward flux. The same calculation gives the breakup clock. We held the ethane state counts and statistical gas model fixed to isolate the effect of changing the entrance channel.

The [Sangwan et al. fit](https://pubmed.ncbi.nlm.nih.gov/25973698/) and [Wang et al. data](https://doi.org/10.1021/jp030657h) were already known from Stage 1. This is a model comparison on the same evidence. The four high-pressure values sample one fit. The pressure-dependent rates are from one study as tabulated in the [MESMER example](https://raw.githubusercontent.com/MESMER-kinetics/MESMER-code/1690b7c2744d17c9cacd3994717ef1f1e8fa6c3f/examples/2Methyl_to_Ethane/CH3_CH3_to_C2H6.xml). We did not optimize any model parameter against them.

## What the electronic calculation tells us

At 3.10 Å, the staggered face-on arrangement is attractive by 1,929 cm⁻¹. The selected edge-on configuration is repulsive by 1,133 cm⁻¹. Both are diagnostic examples excluded from the angular average. Every planned orientation entered the rate calculation, including repulsive ones.

**The electronic method matters.** Adding diffuse basis functions changed the sign of the interaction in 5 of 24 paired sample checks. The median absolute change was 137 cm⁻¹. At 298 K, omitting the correction for fragments sharing each other's basis functions shifts the high-pressure estimate from 2.21 to about 5.1 × 10⁻¹¹ cm³ molecule⁻¹ s⁻¹. We preserved the correction specified in the protocol. These observations motivate a larger-basis check. They do not identify any one method as accurate.

## Resolution check

The initial calculation gave rates 33–59% too low. Reducing its angular sample from 128 to 64 moved the pressure results by up to 16.7%, exceeding the 5% target. After scoring, we extended each Sobol sequence and added five radial midpoints. The [refined grid](evidence/capture/refined.json) covers 256 orientations at 16 radii, 4,096 combinations in total. The original sample is included. It is not an independent validation set.

For the [refined pressure rates](evidence/capture/refined.csv), halving the orientation count changed rates by at most 1.67%, returning to the 11 original radii by 2.83%, and halving the energy spacing by 0.73%. The remaining deficits are 34–60%. These checks address numerical resolution only. The next priority is to verify the interaction energies over 2.85–3.85 Å with larger bases and a second correlated method before expanding the gas simulation.

## Separate check of the surrounding gas

In the [helium scattering test](HELIUM.md), rotational energy transfer alone could account for 18–84% of the original statistical single-collision cooling coefficient across nine modeled cases. That test freezes vibrations. It cannot establish whether the statistical model overestimates total cooling. We left the pressure benchmark unchanged.

## Run locally

From the repository root, use Python 3.12 and `requirements.txt`. The first commands use archived electronic energies. Both pressure calculations accept zero as a control.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python capture_rates.py run --temperature 515 --torr 0 1.15 3.15 6.15 10.2
python capture_rates.py run --temperature 515 --torr 1.15 3.15 6.15 10.2 --refined
python capture_benchmark.py runs/capture
python capture_extension.py runs/capture
python -m unittest discover -s tests -p 'test_capture*.py' -v
```

To reconstruct the quantum grid, install `requirements-quantum.txt` first. Use a fresh directory. The electronic jobs can resume from completed points. Files containing a different geometry or sampling configuration are rejected.

```sh
python capture_surface.py runs/grid --set main --workers 5
python capture_surface.py runs/grid --set check --workers 2
python capture_surface.py runs/grid --set subset --workers 2
python capture_rates.py pack runs/grid runs/surface.jsonl
python capture_benchmark.py runs/rescore --surface runs/surface.jsonl
python capture_replay.py runs/grid runs/replay.json
python capture_refine.py runs/grid --workers 7
python capture_refine.py runs/grid --pack runs/refinement.jsonl
python capture_extension.py runs/rescore --surface runs/surface.jsonl --refinement runs/refinement.jsonl
```

Use `python capture_plot.py runs/benchmark.png` with Matplotlib 3.11.2 to redraw the figure from the archive. The [separate rotor experiment](HELIUM.md) includes CPU and Metal reproduction commands. Every result here is a model of a known channel. No new molecular species or evidence of life was observed.
