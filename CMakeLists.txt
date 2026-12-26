cmake_minimum_required(VERSION 3.20)

project(ada-cpp LANGUAGES C CXX) # C for the vendored libtess2 sources
set(CMAKE_CXX_STANDARD 20)

# Set policy CMP0167 to OLD to suppress warning about FindBoost module deprecation
# CGAL still uses the old FindBoost module, so we need to allow it
if(POLICY CMP0167)
    cmake_policy(SET CMP0167 OLD)
endif()

option(BUILD_WASM "Build the project for WebAssembly" OFF)
option(
    BUILD_STEP_GLB_WASM
    "Build ONLY the OCC-free STEP->GLB wasm module (embind, no OCCT/pyodide/Python)"
    OFF
)
option(
    BUILD_GLB_DIFF_WASM
    "Build ONLY the OCC-free GLB-diff wasm module (embind, no OCCT/pyodide/Python)"
    OFF
)
option(
    BUILD_IFC_GLB_WASM
    "Build ONLY the OCC-free IFC->GLB wasm module (embind, no OCCT/pyodide/Python)"
    OFF
)
option(
    BUILD_BREP_WRITER_WASM
    "Build ONLY the OCC-free B-rep writer wasm module (STEP<->IFC, embind, no OCCT/pyodide/Python)"
    OFF
)
option(
    BUILD_MESHQ_WASM
    "Build ONLY the per-element mesh quality wasm module adacpp_meshq (embind, header-only core)"
    OFF
)
option(
    BUILD_EXTRUDE_WASM
    "Build ONLY the prismatic-extrusion expander wasm module (embind, header-only core)"
    OFF
)
option(
    BUILD_FEA_WASM
    "Build ONLY the FEA kernels wasm module (load combinations / derived components / envelopes; embind)"
    OFF
)
option(
    BUILD_CLASH_WASM
    "Build ONLY the convex-contact clash wasm module (coal; embind, no OCCT/pyodide/Python)"
    OFF
)
option(
    BUILD_GEOM2D_WASM
    "Build ONLY the 2D polygon wasm module adacpp_geom2d (Clipper2; embind, no OCCT/pyodide/Python)"
    OFF
)
option(
    BUILD_SIN_WASM
    "Build ONLY the SIN record index wasm module (embind, zlib; no OCCT/pyodide/Python)"
    OFF
)
option(
    BUILD_STP2GLB_STANDALONE
    "Build ONLY the OCC-free STP2GLB CLI — skip OCCT/CGAL/gmsh/IFC/Python"
    OFF
)
option(
    ADACPP_WITH_GMSH
    "Cross-build gmsh into the pyodide extension (BUILD_WASM + BUILD_PYTHON; the wasm-pyodide preset sets it)"
    OFF
)
option(BUILD_PYTHON "Build the project for Python" ON)
option(BUILD_STP2GLB "Build the STP2GLB executable" ON)
option(BUILD_STP2GLB_TESTING "Build the testing tree." OFF)
option(
    BUILD_DEBUG_TESTING
    "Build the testing tree used primarily for debugging."
    OFF
)

# Standalone OCC-free STP2GLB CLI: never compile the Python module (mirrors how BUILD_STEP_GLB_WASM
# narrows the build). Forced here so the option is self-sufficient — the heavy native deps and the
# python module are both skipped below regardless of how the caller set BUILD_PYTHON.
if(BUILD_STP2GLB_STANDALONE)
    set(BUILD_PYTHON
        OFF
        CACHE BOOL
        "Disabled by BUILD_STP2GLB_STANDALONE"
        FORCE
    )
    # Ship a portable CLI: statically link the C++ runtime so the released binary runs with no conda
    # env, no Visual C++ redistributable, and no dependency on the host libstdc++ version. MSVC ->
    # static /MT runtime; GCC/Clang -> static libstdc++/libgcc (glibc stays dynamic, as intended).
    # Set before any target / FetchContent so every object in the standalone build agrees.
    if(POLICY CMP0091)
        cmake_policy(SET CMP0091 NEW) # honour CMAKE_MSVC_RUNTIME_LIBRARY
    endif()
    if(MSVC)
        set(CMAKE_MSVC_RUNTIME_LIBRARY
            "MultiThreaded$<$<CONFIG:Debug>:Debug>"
            CACHE STRING
            "Static MSVC runtime for the standalone CLI"
            FORCE
        )
    else()
        add_link_options(-static-libstdc++ -static-libgcc)
    endif()
endif()

if(DEFINED TINY_INCLUDE_DIR)
    include_directories(${TINY_INCLUDE_DIR})
    message(STATUS "TINY_INCLUDE_DIR set to ${TINY_INCLUDE_DIR}")
else()
    message(STATUS "TINY_INCLUDE_DIR not set")
endif()

# Vendored libtess2 (native + wasm) — boundary-driven triangulator for the step2glb-style
# tessellation path. ${LIBTESS2_SOURCES} are appended to ADA_CPP_SOURCES in both the native and
# wasm branches below; the tessellator itself is src/geom/neutral/ngeom_tessellate.cpp.
include(cmake/deps_libtess2.cmake)
include_directories(${LIBTESS2_INCLUDE_DIR})

# Vendored detria (native + wasm) — constrained Delaunay for the `cdt` track. Header-only; also
# forces NDEBUG, which detria REQUIRES to stay fail-soft (see cmake/deps_detria.cmake).
include(cmake/deps_detria.cmake)
include_directories(${DETRIA_INCLUDE_DIR})

# Vendored meshoptimizer (native + wasm) — meshopt_simplify cleanup (step2glb merge parity) +
# EXT_meshopt_compression encoders. ${MESHOPT_SOURCES} are appended to ADA_CPP_SOURCES below.
include(cmake/deps_meshopt.cmake)
include_directories(${MESHOPT_INCLUDE_DIR})

# Header-only NGEOM neutral types + the native STEP (Part-21) reader. On the include path so a
# consumer (e.g. src/cad/cad_py_wrap.cpp) can include step_reader.h, whose own ngeom includes are
# unqualified. OCC-free, so this is valid for the wasm build too.
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src/geom/neutral
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cadit/step
)

# Format-neutral FEA result kernels (src/fea): OCC-free, compiled into the nanobind module on every
# target (native + pyodide) and, separately, into the adacpp_fea embind module (wasm_build.cmake).
# Bit-identical results across engines are part of their contract, so they never get FMA contraction
# (GCC contracts by default outside ISO mode) and never -ffast-math; MSVC's /fp:precise default
# does not contract.
set(FEA_SOURCES
    src/fea/fea_arrays.cpp
    src/fea/superpose.cpp
    src/fea/derive.cpp
    src/fea/artefact_io.cpp
    src/fea/envelope.cpp
    src/fea/field_ops.cpp
    src/fea/sin_reader.cpp
    src/fea/shell_stress.cpp
)
if(MSVC)
    set_source_files_properties(
        ${FEA_SOURCES}
        PROPERTIES COMPILE_OPTIONS "/fp:precise"
    )
else()
    set_source_files_properties(
        ${FEA_SOURCES}
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math"
    )
endif()

# Create a list called ADA_CPP_SOURCES of all cpp files inside the src dir
include(cmake/kernel.cmake)
if(BUILD_WASM)
    # Wasm builds now link the cross-built OCCT toolkits (see wasm_occt.cmake), so
    # the OCCT-backed CAD sources that the wasm bindings call must be compiled in
    # too. Anything still missing here is emitted as an `env` import by the side
    # module and traps with `unreachable` when first called (the function table
    # slot is a stub). step_writer.cpp + helpers.cpp back adacpp's STEP write
    # (backend.write_step); without them write_shapes_to_step is an unresolved
    # import. CGAL/gmsh/IfcOpenShell are still wasm-unavailable, so their sources
    # stay in the #else.
    set(ADA_CPP_SOURCES
        src/geom/Color.cpp
        src/geom/Models.cpp
        src/cadit/occt/step_writer.cpp
        src/helpers/helpers.cpp
        # NGEOM OCC-free path (neutral layer is header-only; libtess2 tessellator + the
        # vendored libtess2 C compile for wasm too). Taxonomy path is native-only (ifc).
        src/geom/neutral/ngeom_tessellate.cpp
        src/geom/neutral/ngeom_extrude.cpp
        src/geom/neutral/ngeom_meshopt.cpp
        src/geom/neutral/ngeom_boolean.cpp
        ${KERNEL_SOURCES}
        ${KERNEL_OCCT_SOURCES}
        ${FEA_SOURCES}
        ${LIBTESS2_SOURCES}
        ${MESHOPT_SOURCES}
    )
else()
    set(ADA_CPP_SOURCES
        src/cadit/ifc/ifcop.cpp
        src/cadit/occt/step_to_glb.cpp
        src/cadit/occt/step_writer.cpp
        src/cadit/occt/colors.cpp
        src/cadit/tinygltf/tinygltf.cpp
        src/cadit/tinygltf/tiny_helpers.cpp
        src/helpers/helpers.cpp
        src/geom/Color.cpp
        src/geom/Models.cpp
        src/geom/geometries.cpp
        # NOT src/fem/simple_mesh.cpp: it calls gmsh, so it is compiled only into the separate
        # _ada_cpp_gmsh_ext module (cmake/build_python.cmake) and the core module links no gmsh.
        src/visit/ShapeTesselator.cpp
        src/visit/tess_helpers.cpp
        src/visit/manual/solids/boxes.cpp
        src/visit/TessellateFactory.cpp
        # NGEOM: OCC-free libtess2 path + the taxonomy (ifcopenshell) path
        src/geom/neutral/ngeom_tessellate.cpp
        src/geom/neutral/ngeom_extrude.cpp
        src/cadit/ifc/ngeom_taxonomy_build.cpp
        src/cadit/ifc/ngeom_taxonomy_kernel.cpp
        src/geom/neutral/ngeom_meshopt.cpp
        src/geom/neutral/ngeom_boolean.cpp
        ${KERNEL_SOURCES}
        ${KERNEL_OCCT_SOURCES}
        ${FEA_SOURCES}
        ${LIBTESS2_SOURCES}
        ${MESHOPT_SOURCES}
    )
endif()
set(ADA_CPP_HEADERS
    src/cadit/ifc/ifcop.h
    src/cadit/occt/step_to_glb.h
    src/cadit/occt/step_writer.h
    src/cadit/occt/colors.h
    src/cadit/tinygltf/tiny_helpers.h
    src/geom/Color.h
    src/geom/geometries.h
    src/helpers/helpers.h
    src/visit/ShapeTesselator.h
    src/visit/tess_helpers.h
    src/visit/TessellateFactory.h
)

if(BUILD_WASM)
    set(ADA_CPP_PY_SOURCES
        src/adacpp_py_wrap.cpp
        src/cad/cad_py_wrap.cpp
        src/geom/neutral/extrude_py_wrap.cpp
        src/geom/neutral/topo_py_wrap.cpp
        src/geom/neutral/meshq_py_wrap.cpp
        src/geom2d/geom2d_py_wrap.cpp
        src/fea/fea_py_wrap.cpp
        src/fea/sin_py_wrap.cpp
        src/clash/clash_py_wrap.cpp
    )
else()
    set(ADA_CPP_PY_SOURCES
        src/adacpp_py_wrap.cpp
        src/cad/cad_py_wrap.cpp
        src/geom/neutral/extrude_py_wrap.cpp
        src/geom/neutral/topo_py_wrap.cpp
        src/geom/neutral/meshq_py_wrap.cpp
        src/geom2d/geom2d_py_wrap.cpp
        src/fea/fea_py_wrap.cpp
        src/fea/sin_py_wrap.cpp
        src/clash/clash_py_wrap.cpp
        src/cadit/ifc/ifc_py_wrap.cpp
        src/cadit/occt/occt_py_wrap.cpp
        src/cadit/tinygltf/tiny_py_wrap.cpp
        src/geom/geom_py_wrap.cpp
        src/visit/visit_py_wrap.cpp
    )
    # The gmsh-backed bindings: their own module, the only one linking gmsh (build_python.cmake).
    set(ADA_CPP_GMSH_PY_SOURCES
        src/fem/gmsh_ext_py_wrap.cpp
        src/fem/fem_py_wrap.cpp
        src/fem/simple_mesh.cpp
    )
endif()
set(ADA_CPP_PY_HEADERS
    src/cadit/ifc/ifc_py_wrap.h
    src/cadit/occt/occt_py_wrap.h
    src/cadit/tinygltf/tiny_py_wrap.h
    src/geom/geom_py_wrap.h
    src/fem/fem_py_wrap.h
    src/visit/visit_py_wrap.h
)

# Create a empty list to hold all the linked libs
set(ADA_CPP_LINK_LIBS)

# If building for WebAssembly, use the custom WASM toolchain
if(BUILD_WASM)
    message(STATUS "Building for WebAssembly using Emscripten")
    include(cmake/wasm_toolchain.cmake)
    # Cross-compile a minimal OCCT to wasm via FetchContent. Sets WASM_OCCT_TARGETS
    # for the nanobind module / executables to link against. First spike is
    # FoundationClasses only; module set widens as features land.
    # Skipped for the OCC-free standalone embind modules (STEP->GLB / IFC->GLB / GLB-diff / B-rep
    # writer) — they need no OCCT, so we avoid the heavy cross-build.
    if(
        NOT BUILD_STEP_GLB_WASM
        AND NOT BUILD_GLB_DIFF_WASM
        AND NOT BUILD_IFC_GLB_WASM
        AND NOT BUILD_BREP_WRITER_WASM
        AND NOT BUILD_EXTRUDE_WASM
        AND NOT BUILD_MESHQ_WASM
        AND NOT BUILD_FEA_WASM
        AND NOT BUILD_CLASH_WASM
        AND NOT BUILD_SIN_WASM
        AND NOT BUILD_GEOM2D_WASM
    )
        include(cmake/wasm_occt.cmake)
        # gmsh linked into the pyodide extension against the OCCT above. Off unless asked for: the
        # wasm-pyodide preset (the published pyodide wheel) asks; native builds never come here.
        if(ADACPP_WITH_GMSH AND BUILD_PYTHON)
            include(cmake/wasm_gmsh.cmake)
            list(APPEND ADA_CPP_LINK_LIBS gmsh_wasm)
        endif()
    endif()
endif()

if(BUILD_PYTHON)
    if(BUILD_WASM)
        # Cross-compile against pyodide's Python headers; pyodide modules don't link
        # libpython (it's loaded dynamically by the pyodide runtime), so Development.Module
        # is unavailable. We point CMake at the xbuildenv Python include dir manually
        # via the preset and only request the Interpreter component (host python, for
        # running nanobind's helper scripts at configure time).
        find_package(Python 3.12 REQUIRED COMPONENTS Interpreter)
        if(NOT DEFINED Python_INCLUDE_DIR OR Python_INCLUDE_DIR STREQUAL "")
            message(
                FATAL_ERROR
                "Python_INCLUDE_DIR must be set to the pyodide xbuildenv Python.h location for WASM+PYTHON builds."
            )
        endif()
        set(Python_INCLUDE_DIRS "${Python_INCLUDE_DIR}")
    else()
        find_package(
            Python
            REQUIRED
            COMPONENTS Interpreter Development.Module
            OPTIONAL_COMPONENTS Development.SABIModule
        )
    endif()
endif()

if(NOT BUILD_WASM)
    if(BUILD_STP2GLB_STANDALONE)
        # OCC-free CLI only: skip the heavy native deps (OCCT/CGAL/gmsh/IFC) and pre_checks entirely,
        # the same way BUILD_STEP_GLB_WASM short-circuits the OCCT cross-build. Only Threads is needed
        # to link the CLI (manifold + libtess2 + meshopt are pulled in unconditionally above/below).
        message(
            STATUS
            "BUILD_STP2GLB_STANDALONE: skipping OCCT/CGAL/gmsh/IFC/Python — building the OCC-free CLI only"
        )
        find_package(Threads REQUIRED)
    else()
        include(cmake/pre_checks.cmake)
        # Add dependencies
        include(cmake/deps_cgal.cmake)
        include(cmake/deps_occ.cmake)
        include(cmake/deps_gmsh.cmake)
        include(cmake/deps_ifc.cmake)

        # Find Threads package for pthread support on Linux
        find_package(Threads REQUIRED)
    endif()
endif()

# Manifold mesh-boolean (CSG) for the OCC-free libtess2 path (ngeom_boolean.cpp) — native AND
# wasm (it is self-contained + cross-compiles under emscripten). Included after the toolchain /
# OCCT setup above so EMSCRIPTEN is defined for the wasm EH flags in deps_manifold.cmake.
include(cmake/deps_manifold.cmake)
list(APPEND ADA_CPP_LINK_LIBS manifold)
add_compile_definitions(ADACPP_HAVE_MANIFOLD)

# The 2D polygon library (src/geom2d) on the Clipper2 manifold just brought in: the Python module (every
# target) and the adacpp_geom2d embind module link it.
if(BUILD_PYTHON OR BUILD_GEOM2D_WASM)
    include(cmake/geom2d.cmake)
endif()
if(BUILD_PYTHON)
    list(APPEND ADA_CPP_LINK_LIBS adacpp_geom2d)
endif()

# coal, compiled from source into the convex-contact clash library (src/clash) -- native AND wasm.
# Only where something links it: the Python module (every target) and the adacpp_clash embind module.
if(BUILD_PYTHON OR BUILD_CLASH_WASM)
    include(cmake/deps_coal.cmake)
endif()
if(BUILD_PYTHON)
    list(APPEND ADA_CPP_LINK_LIBS adacpp_clash)
endif()

# zlib for gzip-compressed IFC/STEP input (StreamIndex inflates before indexing). Native only — the
# pixi test/prod envs carry zlib; the wasm build skips gzip (gunzip() is a no-op without the define,
# returning 0 statements rather than crashing). The ADACPP_HAVE_ZLIB define is applied ONLY to the
# Python ext target (build_python.cmake, guarded on ZLIB_FOUND) — NOT globally — so the minimal
# STP2GLB CLI and the C++ test targets (which don't link zlib) compile gunzip() as the no-op stub.
if(NOT BUILD_WASM)
    find_package(ZLIB)
    if(ZLIB_FOUND)
        list(APPEND ADA_CPP_LINK_LIBS ZLIB::ZLIB)
        # The SIN record index (adacpp.fea.sin.build_index) compresses its arrays with zlib.
        list(APPEND ADA_CPP_SOURCES src/fea/sin_index.cpp)
        message(
            STATUS
            "zlib found: gzip-compressed IFC/STEP input enabled (Python ext)"
        )
    else()
        message(STATUS "zlib NOT found: gzip-compressed input disabled")
    endif()
endif()

if(BUILD_STP2GLB)
    message(STATUS "Building the STP2GLB executable")
    include(cmake/build_stp2glb.cmake)
endif()

if(BUILD_PYTHON)
    message(STATUS "Building for Python")
    include(cmake/build_python.cmake)
endif()

# WebAssembly-specific settings
if(BUILD_WASM)
    include(cmake/wasm_build.cmake)
endif()

if(BUILD_DEBUG_TESTING)
    message(STATUS "Building the testing tree.")
    include(tests/cpp/test1.cmake)
endif(BUILD_DEBUG_TESTING)
