"""Extract an auditable minute-by-minute display from the stochastic event files."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from long_time import verify
from origins.planet import unpack

ROOT = Path("evidence/long")
CASES = ("sunlit", "dark", "no_local_methane", "low_sun", "no_ozone", "fine")
GASES = ["C2H6", "H2CO", "CH3OH", "CO", "H2"]


def timeline(folder):
    run = verify(folder)
    population = Counter(run["initial"])
    out = []
    count = hits = 0
    t = correction = 0.0
    with gzip.open(folder / "events.csv.gz", "rt") as stream:
        for event in csv.DictReader(stream):
            step = float(event["waiting_s"]) - correction
            nxt = t + step
            correction = (nxt - t) - step
            t = nxt
            while len(out) <= 60 and 60 * len(out) < t:
                out.append([count, hits, *[population[s] for s in GASES]])
            channel = event["reaction"]
            population.update(unpack(channel))
            count += 1
            hits += int(" + hv " in channel)
    while len(out) <= 60:
        out.append([count, hits, *[population[s] for s in GASES]])
    if out[-1] != [
        run["event_count"],
        run["direct_photolysis"],
        *[run["final"].get(s, 0) for s in GASES],
    ]:
        raise ValueError("Minute totals disagree")
    return out


def build_times(dest, template, styles, web):
    payload = dict(
        hour=timeline(ROOT / "hour"), dark=timeline(ROOT / "dark"), gases=GASES, comparisons=[]
    )
    for case in CASES:
        d = json.loads((ROOT / "ensemble" / (case + ".json")).read_text())
        rows = [[r[g] for r in d["runs"]] for g in GASES]
        if len(rows[0]) != 32 or any(
            min(row) != d["stats"][g]["minimum"] or max(row) != d["stats"][g]["maximum"]
            for g, row in zip(GASES, rows)
        ):
            raise ValueError("Control counts disagree")
        payload["comparisons"].append(rows)
    page = template("time").replace("/*STYLE*/", styles + web("planet.css") + web("time.css"))
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    page = page.replace("/*CODE*/", "const RUNS=" + data + ";\n" + web("time.js"))
    (dest / "time").mkdir(exist_ok=True)
    (dest / "time/index.html").write_text(page)
