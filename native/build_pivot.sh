#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../build
set -- -DPIVOT -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Wall flex.cpp pivot.cpp
if [ "$(uname -s)" = Darwin ]; then
  clang++ "$@" -dynamiclib -fobjc-arc -framework Foundation -framework Metal flex.mm -o ../build/pivot.dylib
else
  clang++ "$@" -shared -fPIC -o ../build/pivot.so
fi
