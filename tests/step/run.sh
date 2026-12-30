#!/usr/bin/env bash
# Build + run the standalone test of large cuts in the STEP reader (header-only: no OCC / nanobind needed).
#
#   bash tests/step/run.sh -fsanitize=address,undefined
#
# A read of freed memory often goes well by luck, so without the address sanitizer this test says little.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
"${CXX:-g++}" -std=c++20 -O1 -g -Wall "$@" -I src/geom/neutral -I src/cadit/step tests/step/test_step_large_cuts.cpp \
    -o "$out/test_step_large_cuts"
"$out/test_step_large_cuts"
