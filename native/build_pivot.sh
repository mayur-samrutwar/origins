#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../build
variant="${1:-pivot}"
set -- -DPIVOT -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Wall flex.cpp pivot.cpp
case "$variant" in
  pivot) ;;
  pivot_track) set -- -DPIVOT_TRACK "$@" ;;
  *) echo "Use pivot or pivot_track" >&2; exit 2 ;;
esac
if [ "$(uname -s)" = Darwin ]; then
  clang++ "$@" -dynamiclib -fobjc-arc -framework Foundation -framework Metal flex.mm -o "../build/$variant.dylib"
else
  clang++ "$@" -shared -fPIC -o "../build/$variant.so"
fi
