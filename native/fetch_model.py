"""Acquire pinned ANI-1xnr weight files from their authors, never executable code."""

import argparse
import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

REVISION = "7f6fedde9e8c03288ea3a7ee6f57f044f6e365c5"
URL = "https://codeload.github.com/atomistic-ml/ani-1xnr/tar.gz/" + REVISION
DIGEST = "f61ca290d57a62bde28c549c618ae6dc5ef31919c95eda2fba1726bb926ab86a"


def fetch(out, archive=None):
    if archive:
        raw = archive.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=120) as page:
            raw = page.read(32 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Archive digest changed. Check the model source and revision.")
    paths = ["rHCNO-5.2R_32-3.5A_a8-4.params", "sae_linfit.dat"]
    for member in range(8):
        for symbol in "HCNO":
            base = f"train{member}/networks/ANN-{symbol}.nnf"
            paths.append(base)
            paths.extend(base + f"-l{i}.{kind}param" for i in range(1, 5) for kind in "bw")
    out.mkdir(parents=True, exist_ok=False)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for name in paths:
            item = archive.getmember(f"ani-1xnr-{REVISION}/model/ani-1xnr/{name}")
            if not item.isfile():
                raise ValueError(f"Unexpected archive member {name}")
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.extractfile(item).read())
    print("Verified and extracted", len(paths), "model files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    fetch(args.out, args.archive)
