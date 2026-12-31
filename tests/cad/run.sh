#!/usr/bin/env bash
# Build + run the standalone C++ tests of src/cad (the face decomposition needs OCCT; run inside the test pixi env:
# `pixi run -e test bash tests/cad/run.sh`). Pass extra compiler flags (e.g. -fsanitize=address) as args.
set -euo pipefail
cd "$(dirname "$0")/../.."
P="${CONDA_PREFIX:?run inside a pixi env}"
obj=$(mktemp -d)
trap 'rm -rf "$obj"' EXIT
LIBS=(TKernel TKMath TKG2d TKG3d TKGeomBase TKBRep TKGeomAlgo TKTopAlgo TKPrim TKShHealing TKBO)
g++ -std=c++20 -O1 -g -Wall -Wno-deprecated-declarations "$@" -I "$P/include/opencascade" -I src/cad \
    tests/cad/test_face_decompose.cpp -o "$obj/t" \
    -L "$P/lib" -Wl,-rpath,"$P/lib" "${LIBS[@]/#/-l}"
"$obj/t"

# the B-rep of a swept profile: plain geometry, no OCCT
g++ -std=c++20 -O1 -g -Wall "$@" -I src/cad tests/cad/test_sweep_brep.cpp -o "$obj/sweep"
"$obj/sweep"

# the numbers IFC GlobalIds are made from: no OCCT
g++ -std=c++20 -O1 -g -Wall "$@" -I src/cad tests/cad/test_ifc_guid.cpp -o "$obj/guid"
"$obj/guid"

# when the mesh cut grows its cutter, and the layer between the project and the CAD kernels, with OCCT and without a kernel
dir="${KERNEL_BUILD_DIR:-build-kernel-tests}"
cmake -S tests/cad -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE=-O1 -DFLAGS="$*" \
    -DCMAKE_PREFIX_PATH="$P"
cmake --build "$dir" -j "${JOBS:-2}"
for t in test_mesh_cut test_kernel test_kernel_none test_series test_series_none test_combine test_combine_none; do
    "$dir/$t"
done
