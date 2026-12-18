#!/usr/bin/env bash
# Build + run the standalone ShapeTesselator test (needs OCCT; run inside the test pixi env:
# `pixi run -e test bash tests/visit/run.sh`). Pass extra compiler flags (e.g. -fsanitize=address) as args.
set -euo pipefail
cd "$(dirname "$0")/../.."
P="${CONDA_PREFIX:?run inside a pixi env}"
obj=$(mktemp -d)
LIBS=(TKernel TKMath TKG2d TKG3d TKGeomBase TKBRep TKGeomAlgo TKTopAlgo TKPrim TKMesh TKShHealing TKBO TKBool TKXSBase)
g++ -std=c++20 -O1 -g -Wall -Wno-deprecated-declarations "$@" -I "$P/include/opencascade" -I src/visit \
    tests/visit/test_shape_tesselator.cpp src/visit/ShapeTesselator.cpp -o "$obj/t" \
    -L "$P/lib" -Wl,-rpath,"$P/lib" "${LIBS[@]/#/-l}"
"$obj/t"
rm -rf "$obj"
