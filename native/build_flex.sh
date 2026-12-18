#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../build
if [ "$(uname -s)" = Darwin ]; then
  clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -dynamiclib -fobjc-arc -framework Foundation -framework Metal flex.cpp flex.mm -o ../build/flex.dylib
else
  clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -shared -fPIC flex.cpp -o ../build/flex.so
fi
