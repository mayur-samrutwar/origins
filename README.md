# Origins

Origins models possible early Earth atmospheres and tracks atomic motion after lightning.

[**Explore 91,383 atoms**](https://mrsr.in/projects/origins/gas) · [Try a collision](https://mrsr.in/projects/origins) · [Run a batch](https://mrsr.in/projects/origins/batch) · [Lightning and UV](https://mrsr.in/projects/origins/study)

## Results

In [one hydrogen-rich gas volume](native/results/rich/summary.json), 116 pairs of starting particles came within 2.5 Å over 100 femtoseconds. **No new covalent bond candidates appeared.** The GPU used a fitted four-element model. The window is too short to estimate a reaction rate.

The [separate three-atom benchmark](revised/evidence/replication/heldout.json) predicted NO in 179 of 32,768 selected N + O₂ collisions. Its [1,200 K rate](evidence/benchmarks/1200.json) was 2.98 times the laboratory estimate.

## Run

[Apple Silicon GPU setup, results and limits](native/README.md) · [Atmosphere setup](GUIDE.md) · [Batch tests](BATCH.md) · [Sources](SOURCES.md)

With Python 3.12, run a lightning pulse from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python trial.py shock runs/pulse --energy 1000 --radius 5.5 --width 2
```
