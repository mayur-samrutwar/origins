#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../build
clang++ -fobjc-arc -std=c++17 -Wall -O3 -fno-fast-math -ffp-contract=off -dynamiclib -framework Foundation -framework Metal fock.mm -o ../build/fock.tmp.dylib
mv ../build/fock.tmp.dylib ../build/fock.dylib
