#!/usr/bin/env bash
# Build + run the standalone tests of the STEP reader (header-only: no OCC / nanobind needed): large cuts, and the index
# of a file, saved and of compressed text (that needs zlib, which the pixi environments have).
#
#   bash tests/step/run.sh -fsanitize=address,undefined
#
# A read outside memory often goes well by luck, so without the address sanitizer these tests say little.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
zlib=()
P="${CONDA_PREFIX:-/usr}"
if [[ -f "$P/include/zlib.h" ]]; then
    zlib=(-DADACPP_HAVE_ZLIB -I "$P/include" -L "$P/lib" "-Wl,-rpath,$P/lib" -lz)
fi
for t in test_step_large_cuts test_stream_index; do
    "${CXX:-g++}" -std=c++20 -O1 -g -Wall "$@" -I src/geom/neutral -I src/cadit/step "tests/step/$t.cpp" \
        "${zlib[@]}" -o "$out/$t" &
    pids+=($!)
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
for t in test_step_large_cuts test_stream_index; do
    "$out/$t"
done
