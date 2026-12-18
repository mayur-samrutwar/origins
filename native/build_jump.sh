#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../build
case "$(uname -s)" in
    Darwin) flags=-dynamiclib; ext=dylib ;;
    *) flags='-fPIC -shared'; ext=so ;;
esac
"${CXX:-c++}" -std=c++17 -O3 -pthread -fno-fast-math -ffp-contract=off -Wall -Wextra $flags jump.cpp -o "../build/jump.tmp.$ext"
mv "../build/jump.tmp.$ext" "../build/jump.$ext"
