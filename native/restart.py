"""Atomic, pickle-free continuation of a gas parcel, including the contact monitor."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def state_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def save_checkpoint(out, meta, mon, step, stats, x, v, force):
    """The current acceleration is already known. Never repeat the boundary step."""
    trace = (out / "trace.csv").read_bytes()
    record = dict(
        format=1,
        step=step,
        meta=meta,
        stats=stats,
        trace_size=len(trace),
        trace_sha256=digest(trace),
        initial_sha256=digest((out / "initial.npz").read_bytes()),
        state_sha256=state_hash(x, v, force),
        monitor=dict(
            steps=mon.steps,
            closest=mon.closest,
            encounters=sorted(mon.encounters),
            max_stretch=mon.max_stretch,
            events=mon.events,
            active=list(mon.active.values()),
        ),
    )
    temp = out / "checkpoint.tmp"
    with temp.open("wb") as f:
        np.savez(f, record=np.array(json.dumps(record, allow_nan=False)), x=x, v=v, force=force)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, out / "checkpoint.npz")


def load_checkpoint(folder):
    folder = Path(folder)
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as a:
        record = json.loads(str(a["record"]))
        x, v, force = a["x"], a["v"], a["force"]
    if record["format"] != 1 or state_hash(x, v, force) != record["state_sha256"]:
        raise ValueError("Invalid checkpoint state")
    trace = (folder / "trace.csv").read_bytes()[: record["trace_size"]]
    if digest(trace) != record["trace_sha256"]:
        raise ValueError("Checkpoint trace mismatch")
    path = folder / "initial.npz"
    if digest(path.read_bytes()) != record["initial_sha256"]:
        raise ValueError("Checkpoint input mismatch")
    with np.load(path, allow_pickle=False) as a:
        state = dict(a)
    meta = record["meta"]
    if state_hash(*(state[k] for k in ("species", "molecule", "x", "v"))) != meta["initial_sha256"]:
        raise ValueError("Invalid starting state")
    for a in (x, v, force):
        if a.shape != (meta["atoms"], 3) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("Invalid checkpoint array")
    if not (
        0 < record["step"] <= meta["planned_steps"]
        and record["monitor"]["steps"] == record["step"] + 1
    ):
        raise ValueError("Invalid checkpoint step")
    return record, trace, state, x, v, force


def restore_monitor(mon, data):
    mon.steps = data["steps"]
    mon.closest = data["closest"]
    mon.encounters = set(map(tuple, data["encounters"]))
    mon.max_stretch = data["max_stretch"]
    mon.events = data["events"]
    mon.active = {(e["kind"], e["i"], e["j"]): e for e in data["active"]}
