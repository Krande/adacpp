#!/usr/bin/env bash
# Build + run the standalone GLB diff core test. Needs nlohmann_json (from a pixi env: run as
# `pixi run -e test bash tests/diff/run.sh [-fsanitize=address]`); the meshoptimizer sources are vendored.
set -euo pipefail
cd "$(dirname "$0")/../.."
P="${CONDA_PREFIX:?run inside a pixi env}"
obj=$(mktemp -d)
"${CXX:-g++}" -std=c++20 -O1 -g -Wall "$@" -I "$P/include" -I src/diff -I src/clash -I third_party/meshoptimizer/src \
    tests/diff/test_glb_diff.cpp src/geom/neutral/ngeom_meshopt.cpp third_party/meshoptimizer/src/*.cpp -o "$obj/t"
"$obj/t"
rm -rf "$obj"
