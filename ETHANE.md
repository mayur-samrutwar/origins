# Can two methyl radicals form stable ethane?

**The model predicts collisional stabilization, but fails the rate benchmark.** It overpredicts all 11 measured rates. One falls within the reported error band. At each temperature the rate rises with helium pressure, as observed. The predicted increase is too steep in all three series.

[Locked predictions](https://github.com/mayur-samrutwar/origins/commit/f61687ba016950eb6f16ccd11356d3c2d4d14cdb) · [Scoring rules](evidence/ethane/protocol.md) · [All comparisons](evidence/ethane/comparison.csv) · [Scores](evidence/ethane/results.json) · [Numerical checks](evidence/ethane/audit.json)

![Measured and predicted methyl recombination rates and percentage errors at 305, 515 and 715 K](evidence/ethane/benchmark.png)

| Helium temperature | Pressure, Torr | Measured k | Predicted k | Error range | Inside band |
|---|---:|---:|---:|---:|---:|
| 305 K | 3.10–10.1 | 4.81–5.27 | 5.68–6.39 | +18–21% | 0/3 |
| 515 K | 1.15–10.2 | 1.29–2.64 | 1.71–3.93 | +33–49% | 0/4 |
| 715 K | 1.70–10.2 | 0.58–1.28 | 0.64–1.68 | +11–31% | 1/4 |

Both k columns are in 10⁻¹¹ cm³ molecule⁻¹ s⁻¹. The event rate is k[CH₃]². Each event consumes two radicals. The largest miss occurred at 515 K and 10.2 Torr. The only in-band prediction was at 715 K and 1.7 Torr.

## What was tested

We supplied two methyl radicals, a possible ethane structure and a helium bath. The model estimates how often a reactive encounter cools below the energy required to split back into two methyl radicals before it breaks up. There is no fitted association coefficient, imposed cooling direction or target yield. **The possible product and unit capture efficiency on the singlet surface are assumptions.** The experiment measures a recombination rate inferred from radical kinetics. The model uses a threshold crossing as a proxy. This calculation cannot establish spontaneous discovery of a C–C bond or lasting stability in an early atmosphere.

We published the code, molecular inputs, forecasts and pass rule before inspecting the individual rates in the comparison table. The reaction, some literature trends and earlier reference points were already known. The primary set is every active entry in the 100–1,000 K domain of the [pinned MESMER example](https://raw.githubusercontent.com/MESMER-kinetics/MESMER-code/1690b7c2744d17c9cacd3994717ef1f1e8fa6c3f/examples/2Methyl_to_Ethane/CH3_CH3_to_C2H6.xml), attributed to [Wang et al. (2003)](https://doi.org/10.1021/jp030657h). We took the rates and absolute errors from this secondary compilation. We assign no confidence level to its error fields. The [NIST fit](https://kinetics.nist.gov/kinetics/Detail?id=2003WAN%2FHOU11414-11426%3A1) gives a pressure limit and does not supply these individual values.

The prespecified rule requires all 11 predictions inside the supplied bands and passing numerical checks. Geometric mean fold error was **1.27×** for the new model and **1.80×** for the [existing gas network](bath_benchmark.py) with its published coefficient. All 11 new predictions and four network predictions were within a factor of two. The network did slightly better at 305 K. These 11 points come from one study.

The 171 commented-out entries stay separate. Mean fold errors were 1.33× for 102 Slagle Ar rows in Torr, 1.16× for 28 Slagle Ar rows in number density, 1.32× for nine Slagle He rows and 1.35× for 32 Pereira He rows. File labels distinguish XML blocks. They imply no ranking or independence. [Blitz et al., section 4.2](https://eprints.whiterose.ac.uk/id/eprint/89226/8/CH3_%2B_CH3_final_manuscript.pdf#page=26) discuss method differences and absorption cross-section corrections. We retain the table values unchanged.

## How long does the model product survive?

A [separate calculation after scoring](evidence/ethane/survival.json) kept every energy level down to the ground state. A cooled complex could absorb energy and dissociate again. At an age of **1 µs**, the population below threshold was **98.73–99.997% of the first-passage estimate**. This ratio compares two model observables. It is neither the percentage of all radical encounters yielding ethane nor an experimental survival measurement. For example, at 715 K and 1.7 Torr the below-threshold fraction of *reactive captures* at 1 µs is about 7.85%.

The [propagator](ethane_survival.py) approximates the time evolution by 64 implicit steps, equivalent to averaging over a distribution of ages with mean 1 µs and relative width 12.5%. Using 16 steps instead changed results by at most 0.13%. Increasing the energy spacing from 10 to 20 cm⁻¹ changed them by up to 2.29%. The small difference between the two observables is specific to this model. No other chemical channels, wall losses or radiation enter this check.

## What limits the prediction?

- **Capture.** The assumed attraction gives a high-pressure coefficient proportional to T¹ᐟ⁶. The [Sangwan et al. fit](https://pubmed.ncbi.nlm.nih.gov/25973698/) falls as T⁻⁰·³⁷ between 292 and 714 K. At 714 K our limit is 1.98 times theirs. This previously known comparison is separate from the 11 measurements.
- **Bond energy.** Our zero-point-corrected dissociation energy is 354.27 kJ/mol. The 0 K formation enthalpies for [methyl](https://atct.anl.gov/Thermochemical%20Data/version%201.130/species/?species_number=32) and [ethane](https://atct.anl.gov/Thermochemical%20Data/version%201.130/species/?species_number=28) in ATcT v1.130 imply 2 × 149.874 − (−68.38) = 368.13 kJ/mol. Our value is 3.8% low. Using CCSD or MP2 electronic energies in separate sensitivity runs shifts rates by up to 16% or 35%. These changes quantify method sensitivity only.
- **Energy transfer.** The assumed redistribution rule is identical for each bath. Mass and dispersion affect the encounter frequency. Neither the energy exchanged per encounter nor orientation-dependent capture was determined from collision trajectories.
- **Next test.** Determine the temperature dependence of capture from independent, orientation-resolved methyl-pair calculations. Check that pressure limit first. Then measure energy transfer in separate ethane–helium collision simulations. Keep this comparison unchanged and reserve new data to test a revised model.

[Equations, assumptions and checks](evidence/ethane/methods.md)

## Run locally

Use Python 3.12 from the repository root. The command below uses saved quantum calculations, accepts a pressure and temperature grid, and prints CSV. The code accepts other bath gases as extrapolations. Its numerical input range is wider than the tested conditions.

```sh
python -m pip install -r requirements.txt
python ethane.py --temperature 305 515 715 --pressure 0 1.7 3.1 10.2 --gas He
python -m unittest discover -s tests -p 'test_ethane.py' -v
```

To reproduce the comparison, choose a new output directory. The reader verifies the upstream file hash. The scorer checks the original locked prediction file and its inputs. A fresh forecast can be compared with the locked file separately. Small floating-point differences across systems are expected.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p runs/ethane
curl -fLsS 'https://raw.githubusercontent.com/MESMER-kinetics/MESMER-code/1690b7c2744d17c9cacd3994717ef1f1e8fa6c3f/examples/2Methyl_to_Ethane/CH3_CH3_to_C2H6.xml' -o runs/ethane/data.xml
python ethane_forecast.py runs/ethane/data.xml runs/ethane/forecast.json
python ethane_audit.py runs/ethane/audit.json
python ethane_score.py runs/ethane/data.xml runs/ethane --audit runs/ethane/audit.json
python ethane_survival.py runs/ethane/survival.json
```

To recalculate the isolated species in separate directories, install `requirements-quantum.txt` and run the following commands. Keep the archived inputs intact. The optional figure script uses Matplotlib 3.11.2.

```sh
python ethane_inputs.py runs/ethane/molecules
python ethane_inputs.py runs/ethane/fine_modes --species CH3 C2H6 --step .001
python ethane_plot.py runs/ethane/comparison.csv runs/ethane/benchmark.png
```
