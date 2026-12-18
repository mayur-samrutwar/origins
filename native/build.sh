#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../build
clang++ -fobjc-arc -std=c++17 -Wall -O3 -fno-fast-math -ffp-contract=off -dynamiclib -framework Foundation -framework Metal -framework MetalPerformanceShaders reactive.mm -o ../build/lib_origins_metal.tmp.dylib
mv ../build/lib_origins_metal.tmp.dylib ../build/lib_origins_metal.dylib
