"""Compact a parcel's event stream losslessly for the public evidence directory."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path


def archive(source, dest):
    raw = json.loads((source / "summary.json").read_text())
    if raw["checked_frames"] != raw["steps"] + 1:
        raise ValueError("Incomplete trace")
    dest.mkdir(parents=True, exist_ok=False)
    if len(raw["events"]) > 1000:
        events = raw.pop("events")
        content = json.dumps(events, separators=(",", ":"), allow_nan=False).encode()
        data = gzip.compress(content, compresslevel=9, mtime=0)
        assert json.loads(gzip.decompress(data)) == events
        (dest / "events.json.gz").write_bytes(data)
        raw["event_archive"] = dict(
            file="events.json.gz", count=len(events), sha256=hashlib.sha256(data).hexdigest()
        )
    (dest / "summary.json").write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")
    shutil.copyfile(source / "trace.csv", dest / "trace.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    archive(args.source, args.dest)
