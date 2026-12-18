# Browser batch validation

[Run a batch](https://mrsr.in/projects/origins/batch) · [Settings and methods](GUIDE.md) · [Original study](REPORT.md)

## 65,536 fresh encounters

The [large run](browser_evidence/large.json) used the 2 μs pulse, thermal O₂ levels, a 5 ps limit and first seed 20,300,000. Every N + O₂ draw ran at both 0.05 and 0.025 fs. The model identified **339 same-partner exchanges** (0.517%, 95% Wilson sampling interval 0.465–0.575%). There were 65,185 non-exchanges, nine unresolved trajectories and three cases in which both steps produced NO but disagreed on the oxygen partner. No run failed the numerical quality checks. All draws remain in the denominator.

[Full CSV, gzip](browser_evidence/large.csv.gz) · [Open this setup](https://mrsr.in/projects/origins/batch?count=65536&seed=20300000&pulse=2&levels=1&horizon=5000)

We rechecked [426 cases in Fortran](browser_evidence/native.csv) using the same force surfaces. The selection included all exchanges, timeouts, disagreements, contacts lasting at least 20 fs with the reported partner on either grid and every 1,024th draw. At 0.025 fs the native implementation reproduced the same partner for all 339 matches. At 0.0125 fs all 339 still produced NO, but four switched partner. **335 of 65,536 (0.511%)** passed the stricter three-step test. Oxygen labels track atom identity. Switching labels leaves the chemical formula unchanged, while exposing sensitivity of the trajectory. The two-step browser test retains those four cases.

These are isolated three-atom trajectories on fitted surfaces. Heating histories come from the neutral shock model. Quantized initial vibration includes zero-point energy, followed by classical motion. The model still overpredicts the laboratory rate estimate by 2.98× at 1,200 K. The interval covers finite sampling alone. The result cannot establish NO yield per flash or the presence of life.

## What changed when conditions changed?

The [paired runs](browser_evidence/paired.json) reuse 8,192 seeds starting at 20,261,218. Each row has its own denominator. Do not pool them.

| Heating | Initial O₂ vibration | Limit | Same-partner exchanges | Unresolved |
| --- | --- | ---: | ---: | ---: |
| [Impulse](browser_evidence/0_0_1200.csv.gz) | Classical | 1.2 ps | 45 | 34 |
| [Impulse](browser_evidence/0_0_5000.csv.gz) | Classical | 5 ps | 45 | 1 |
| [2 μs](browser_evidence/2_0_5000.csv.gz) | Classical | 5 ps | 45 | 1 |
| [2 μs](browser_evidence/2_1_5000.csv.gz) | Thermal levels | 5 ps | 45 | 1 |

The longer window resolved 33 timeouts as non-exchanges. The two 5 ps classical samples shared 44 exchange seeds and 42 oxygen partners. The two 2 μs samples shared only 38 exchange seeds despite equal totals. These comparisons show sensitivity of individual paths. They do not establish that reaction rates are equal.

The estimated number of incoming N + O₂ crossings per kg during release fell from 9.92 × 10¹⁶ for the [impulse](evidence/inputs/shock_N_O2.json) to 1.91 × 10¹³ for the [2 μs pulse](evidence/transfer/pulse2_input.json). Equal conditional fractions can accompany very different numbers of available encounters.

## Speed and accuracy

[Timings and endpoint digest](browser_evidence/speed.json) for 512 identical draws, three passes per configuration in rotated order. Node.js 22.22.0 ran the worker arithmetic on arm64 macOS. These particular wall times include thread startup, just-in-time compilation and endpoint hashing. They exclude the browser interface, plots and CSV generation.

| Configuration | Median | Relative throughput |
| --- | ---: | ---: |
| [Previous solver](https://github.com/mayur-samrutwar/origins/tree/4a79b5c6aba99e9e32f351fa385af86701015a41), one worker with display samples | 20.95 s | 1× |
| Specialized polynomial, one worker with display samples | 5.17 s | 4.05× |
| Specialized polynomial, four workers without display samples | 1.97 s | 10.64× |

The build expands the polynomial and its gradient in the original arithmetic order. No forces, steps or failed cases are skipped. Both endpoint records for every seed had identical serialized values across all nine passes. The full 65,536-draw run used the browser queue through Node with four workers and completed in 211.4 s. Speed varies with hardware, browser and workload.

## Reproduce

From the repository root with the Python dependencies, Node.js 22 and compiled native surfaces described in [the guide](GUIDE.md), use new output paths for each run. The speed comparison also needs the baseline Git commit locally.

```sh
python build_site.py runs/site/projects/origins
python browser_bench.py speed runs/bench
python browser_bench.py paired runs/paired --count 8192
node browser_batch.cjs runs/site/projects/origins/worker.js runs/large.csv --seed 20300000 --count 65536 --pulse 2 --levels --horizon 5000 --workers 4
python browser_crosscheck.py runs/native.csv
python browser_audit.py
```

The final two commands read the archived large run. The cross-check reconstructs its initial states and propagates the selected subset. The audit checks the saved rows, counts, partner matches and timing medians without repeating the dynamics. Independent JavaScript engines and native compilers can differ on sensitive paths.
