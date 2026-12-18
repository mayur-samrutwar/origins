#!/bin/sh
# From the repository root, with the native Python environment active.
set -eu
cd "$(dirname "$0")/.."
weights=${1:-build/ani-1xnr}
out=${2:-runs/parcels}
if [ -e "$out" ]; then
    echo "Choose an unused output directory to preserve earlier results." >&2
    exit 1
fi
mkdir -p "$out"
sh native/build.sh
python native/validate.py "$weights" --output "$out/parity.json"
python native/benchmark.py "$weights" "$out/benchmark.json"
python native/audit.py "$out/scale.json"
python native/water.py "$out/water.json"
run_parcel() {
    case_name=$1
    shift
    python native/run.py "$weights" "$out/$case_name" "$@"
}
run_parcel cool --scenario ambient --molecules 1024 --steps 5000 --dense --save
run_parcel shock --scenario impulse --molecules 1024 --steps 5000 --dense --save
run_parcel fine --scenario impulse --molecules 1024 --steps 10000 --dt .1
run_parcel wide --scenario cooling --molecules 32768 --steps 500 --dense
run_parcel uvparcel --scenario uv --molecules 4096 --steps 2000 --dt .1 --thermal
run_parcel wetjump --scenario hydrogen-jump --molecules 4096 --steps 2000 --dt .1 --thermal
run_parcel rich --scenario hydrogen --molecules 45056 --steps 1000 --dt .1 --seed 418
run_parcel hot --scenario hydrogen --molecules 45056 --steps 1000 --dt .1 --seed 418 --thermal --h2-fci
