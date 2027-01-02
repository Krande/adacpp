#!/usr/bin/env bash
# Build + run the standalone NGEOM unit tests (no OCC / nanobind needed).
# libtess2 is C: compile its sources with gcc, link the C++ tests with g++.
set -euo pipefail
cd "$(dirname "$0")/../.."

# -I third_party/detria: ngeom_tessellate.cpp includes detria.hpp (the `cdt` track), so the
# tessellation-linked suites below need it on the include path.
INC="-I src/geom/neutral -I third_party/libtess2/Include -I third_party/detria"
TESS_SRC=(third_party/libtess2/Source/*.c)

obj=$(mktemp -d)
# -DNDEBUG: drop libtess2's debug asserts; real sweep errors fail soft via setjmp/longjmp
# (tessTesselate returns 0), which the tessellator handles with a shrunk-hole retry.
gcc -c -O2 -DNDEBUG -I third_party/libtess2/Include "${TESS_SRC[@]}"
mv ./*.o "$obj"/

# ngeom_meshopt (EXT_meshopt_compression codecs) + the vendored meshoptimizer — needed by the GLB
# writer's inline meshopt option (ngeom_glb.h -> ngeom_meshopt.h).
mkdir -p "$obj/mo"
g++ -std=c++20 -O2 -c -I third_party/meshoptimizer/src third_party/meshoptimizer/src/*.cpp \
    src/geom/neutral/ngeom_meshopt.cpp
mv ./*.o "$obj/mo"/

# header-only suites
for t in test_analytic test_bspline test_decode test_weld; do
    g++ -std=c++20 -O2 -Wall $INC "tests/ngeom/$t.cpp" -o "$obj/$t"
    "$obj/$t"
done
g++ -std=c++20 -O2 -Wall $INC -I src/cad tests/ngeom/test_outline.cpp -o "$obj/test_outline"
"$obj/test_outline"
# ngeom_glb pulls ngeom_meshopt (the inline meshopt option) -> link the meshopt impl
g++ -std=c++20 -O2 -Wall $INC -I third_party/meshoptimizer/src tests/ngeom/test_ngeom_glb.cpp "$obj/mo"/*.o \
    -o "$obj/test_ngeom_glb"
"$obj/test_ngeom_glb"
# ngeom_meshopt simplify + codec input/output validation under ASan/UBSan
g++ -std=c++20 -O1 -g -Wall -fsanitize=address,undefined -fno-sanitize-recover=undefined \
    $INC -I third_party/meshoptimizer/src \
    tests/ngeom/test_meshopt.cpp src/geom/neutral/ngeom_meshopt.cpp third_party/meshoptimizer/src/*.cpp \
    -o "$obj/test_meshopt"
"$obj/test_meshopt"
# STEP Part-21 tokenizer and strings — header-only, no OCC/libtess2
for t in test_spf_text test_step_part21; do
    g++ -std=c++20 -O2 -Wall -I src/cadit/step "tests/step/$t.cpp" -o "$obj/$t"
    "$obj/$t"
done

# tessellation-linked suites: libtess2 objects + the tessellator + the boolean stub
# (ngeom_tessellate.cpp references mesh_boolean; ngeom_boolean.cpp without ADACPP_HAVE_MANIFOLD
# compiles the no-op stub, so these link OCC/Manifold-free). -pthread: ngeom_tessellate.cpp uses
# std::thread for opt-in root-parallel tessellation.
TESS_LINK="src/geom/neutral/ngeom_tessellate.cpp src/geom/neutral/ngeom_boolean.cpp"
g++ -std=c++20 -O2 -Wall -pthread $INC tests/ngeom/test_tessellate.cpp $TESS_LINK "$obj"/*.o -o "$obj/test_tessellate"
"$obj/test_tessellate"
g++ -std=c++20 -O2 -Wall -pthread $INC tests/ngeom/test_solidify_manifold.cpp $TESS_LINK "$obj"/*.o \
    -o "$obj/test_solidify_manifold"
"$obj/test_solidify_manifold"
g++ -std=c++20 -O2 -Wall -pthread $INC -I src/cadit/step tests/step/test_step_reader.cpp $TESS_LINK "$obj"/*.o \
    -o "$obj/test_step_reader"
"$obj/test_step_reader"

# What the STEP and IFC readers make of B-splines, damaged ones too: under the sanitizers, since an
# index past the end of a vector often gives a number and no crash.
g++ -std=c++20 -O1 -g -Wall -pthread -fsanitize=address,undefined -fno-sanitize-recover=undefined $INC \
    -I src/cadit/step tests/ngeom/test_bspline_files.cpp $TESS_LINK "$obj"/*.o -o "$obj/test_bspline_files"
"$obj/test_bspline_files"

# What the readers' per-solid caches cost to clear, counted in buckets.
g++ -std=c++20 -O1 -g -Wall -pthread -fsanitize=address,undefined -fno-sanitize-recover=undefined $INC \
    -I src/cadit/step tests/step/test_reader_caches.cpp -o "$obj/test_reader_caches"
"$obj/test_reader_caches"

# Cuts of large bodies; a script of its own, as the CI runs it too.
bash tests/step/run.sh -fsanitize=address,undefined

# prismatic extrusion: the section builder links the tessellator (it triangulates caps through
# libtess2); the expander it tests is header-only.
g++ -std=c++20 -O2 -Wall -pthread $INC tests/ngeom/test_extrude.cpp src/geom/neutral/ngeom_extrude.cpp \
    $TESS_LINK "$obj"/*.o -o "$obj/test_extrude"
"$obj/test_extrude"

echo "ngeom: all suites passed"
