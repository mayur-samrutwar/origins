#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../build
if [ "$(uname -s)" = Darwin ]; then
  clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -dynamiclib -fobjc-arc -framework Foundation -framework Metal helium.cpp helium.mm -o ../build/helium.dylib
else
  clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -shared -fPIC helium.cpp -o ../build/helium.so
fi
