#!/usr/bin/env bash
# Build + run the geom2d known-answer tests: only Clipper2 and the adacpp_geom2d library are compiled
# (no OCCT, no nanobind, no manifold objects).
#
#   bash tests/geom2d/run.sh            # native (the `test` env)
#   bash tests/geom2d/run.sh --wasm     # the same tests compiled with em++, run under node (the `wasm` env)
#
# Build dirs: build-geom2d-tests[-wasm] (override with GEOM2D_BUILD_DIR); JOBS sets the parallelism (default 2).
set -euo pipefail
cd "$(dirname "$0")/../.."

JOBS="${JOBS:-2}"
if [[ "${1:-}" == "--wasm" ]]; then
    dir="${GEOM2D_BUILD_DIR:-build-geom2d-tests-wasm}"
    # The env's native compiler activation exports CFLAGS/CXXFLAGS (-march=..., -fno-plt) that em++
    # rejects; the main wasm build drops them in cmake/wasm_toolchain.cmake, this one before configure.
    unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
    emcmake cmake -S tests/geom2d -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build "$dir" --target test_geom2d -j "$JOBS"
    node "$dir/test_geom2d.js"
else
    dir="${GEOM2D_BUILD_DIR:-build-geom2d-tests}"
    cmake -S tests/geom2d -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build "$dir" --target test_geom2d -j "$JOBS"
    "$dir/test_geom2d"
fi
