# Origins

Origins simulates how lightning and solar UV affect early Earth's atmosphere, then tracks individual collisions between nitrogen and oxygen species.

[**Run a collision**](https://mrsr.in/projects/origins) · [**Run a batch**](https://mrsr.in/projects/origins/batch) · [Lightning, UV and saved runs](https://mrsr.in/projects/origins/study)

## Results

Of 32,768 simulated N + O₂ collisions under shock conditions, [**179 formed nitric oxide (NO)**](revised/evidence/replication/heldout.json) with the same oxygen atom at both time steps.

At 1,200 K the model predicted a reaction rate [**2.98× the laboratory estimate**](evidence/benchmarks/1200.json). The collision count cannot establish how much NO a real lightning flash produces.

## Run

Open [Origins.html](Origins.html) locally to replay the saved trajectories. To simulate a new lightning pulse with Python 3.12, run

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python trial.py shock runs/pulse --energy 1000 --radius 5.5 --width 2
```

[Setup](GUIDE.md) · [Batch tests and timings](BATCH.md) · [Results and limitations](REPORT.md) · [Data sources](SOURCES.md)
