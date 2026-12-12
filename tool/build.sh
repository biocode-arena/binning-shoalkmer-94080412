#!/bin/sh
set -eu
case "$0" in
    */*) cd "${0%/*}" ;;
esac
g++ -std=c++17 -O3 -march=native -ffp-contract=fast -fno-math-errno -fopenmp -DNDEBUG shoal.cpp -o shoal
