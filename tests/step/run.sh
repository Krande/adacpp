#!/usr/bin/env bash
# Build + run the standalone tests of the STEP reader (header-only: no OCC / nanobind needed): of large cuts, and of the
# limits of what a file may ask for.
#
#   bash tests/step/run.sh -fsanitize=address,undefined
#
# A read of freed memory often goes well by luck, so without the address sanitizer the first says little. The limits
# have to hold where size_t has 32 bits, too:
#
#   CXX=em++ RUNNER=node bash tests/step/run.sh -sALLOW_MEMORY_GROWTH -fexceptions
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
build_and_run() {
    "${CXX:-g++}" -std=c++20 -O1 -g -Wall "$@" -I src/geom/neutral -I src/cadit/step "tests/step/$test.cpp" \
        -o "$out/$test.js"
    ${RUNNER:-} "$out/$test.js"
}
test=test_step_large_cuts build_and_run "$@" &
test=test_amount_limits build_and_run "$@"
wait $!
