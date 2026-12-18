# File I/O for the single-threaded embind modules: WASMFS (in-heap by default, which is what node
# runs) plus an OPFS mount whose files are FileSystemSyncAccessHandles (src/wasmio). emscripten's own
# OPFS backend needs -pthread (SharedArrayBuffer, so a cross-origin-isolated page) or JSPI; without
# either its mount reports success and every file operation on it traps. This backend does its I/O
# synchronously from the worker instead. The JS API (opfsMount / opfsOpen / ...) is exported next to
# FS, so it also lands in the generated .d.ts.
# GLB_SHARDS: also link the sharded-conversion helper (src/wasmio/glb_shards.js -> Module.glbShards)
# -- the STEP/IFC->GLB modules, whose StepGlbShard / IfcGlbShard verbs it drives.
function(adacpp_wasm_fs target)
    cmake_parse_arguments(_fs "GLB_SHARDS" "" "" ${ARGN})
    set(_runtime
        "'FS','opfsMount','opfsOpen','opfsDetach','opfsReserve','opfsSettle','mountOpfs'"
    )
    set(_libs "--js-library=${CMAKE_SOURCE_DIR}/src/wasmio/opfs_sync.js")
    set(_deps
        ${CMAKE_SOURCE_DIR}/src/wasmio/opfs_sync.js
        ${CMAKE_SOURCE_DIR}/src/wasmio/fs_writefile.js
    )
    if(_fs_GLB_SHARDS)
        string(APPEND _runtime ",'glbShards'")
        list(
            APPEND _libs
            "--js-library=${CMAKE_SOURCE_DIR}/src/wasmio/glb_shards.js"
        )
        list(APPEND _deps ${CMAKE_SOURCE_DIR}/src/wasmio/glb_shards.js)
    endif()
    target_sources(
        ${target}
        PRIVATE ${CMAKE_SOURCE_DIR}/src/wasmio/opfs_sync_backend.cpp
    )
    # WASMFS's backend classes are internal headers of the emscripten tree (pinned: 4.0.9).
    target_include_directories(
        ${target}
        PRIVATE ${EMSCRIPTEN_ROOT_PATH}/system/lib/wasmfs
    )
    target_link_options(
        ${target}
        PRIVATE
            "-sWASMFS=1"
            "-sFORCE_FILESYSTEM=1"
            ${_libs}
            "-sEXPORTED_RUNTIME_METHODS=[${_runtime}]"
            # WASMFS's FS.writeFile appends to an existing file; this one replaces it.
            "--post-js=${CMAKE_SOURCE_DIR}/src/wasmio/fs_writefile.js"
    )
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_deps})
endfunction()

# One standalone embind module (adacpp_<name>.js + .wasm + .d.ts). Every module is built the same way:
#   * -fwasm-exceptions at compile AND link time. Without it any C++ throw (std::bad_alloc included)
#     aborts the whole wasm instance instead of reaching a try/catch; manifold (deps_manifold.cmake)
#     is built with it too, so the modules that link manifold need it to match.
#   * -sMAXIMUM_MEMORY=4GB with memory growth, an ES6 MODULARIZEd factory called EXPORT_NAME, the
#     web/worker/node environments, and a .d.ts next to the .js.
# Arguments:
#   OUTPUT_NAME     the file stem (adacpp_fea -> adacpp_fea.js)
#   EXPORT_NAME     the factory the JS imports (createAdacppFea)
#   SOURCES         the module's sources
#   COMPILE_OPTIONS extra compile flags (put before -fwasm-exceptions)
#   LINK_OPTIONS    extra link flags (put right after -lembind)
#   FS              also link the WASMFS + OPFS file layer (adacpp_wasm_fs)
#   GLB_SHARDS      FS plus the sharded-conversion helper (the STEP/IFC->GLB modules)
# Libraries, include directories and anything else stay with the caller, on the target.
function(adacpp_embind_module target)
    cmake_parse_arguments(
        _m
        "FS;GLB_SHARDS"
        "OUTPUT_NAME;EXPORT_NAME"
        "SOURCES;COMPILE_OPTIONS;LINK_OPTIONS"
        ${ARGN}
    )
    add_executable(${target} ${_m_SOURCES})
    set_target_properties(
        ${target}
        PROPERTIES OUTPUT_NAME "${_m_OUTPUT_NAME}" SUFFIX ".js"
    )
    target_compile_options(
        ${target}
        PRIVATE ${_m_COMPILE_OPTIONS} -fwasm-exceptions
    )
    target_link_options(
        ${target}
        PRIVATE
            "-lembind"
            ${_m_LINK_OPTIONS}
            "-fwasm-exceptions"
            "-sALLOW_MEMORY_GROWTH=1"
            "-sMAXIMUM_MEMORY=4294967296"
            "-sMODULARIZE=1"
            "-sEXPORT_ES6=1"
            "-sEXPORT_NAME=${_m_EXPORT_NAME}"
            "-sENVIRONMENT=web,worker,node"
            "--emit-tsd"
            "${_m_OUTPUT_NAME}.d.ts"
            "-sSTACK_SIZE=1048576"
    )
    if(_m_GLB_SHARDS)
        adacpp_wasm_fs(${target} GLB_SHARDS)
    elseif(_m_FS)
        adacpp_wasm_fs(${target})
    endif()
endfunction()

# The format-neutral FEA kernels (load-combination superposition, derived components, envelopes,
# AFBL/AFEL writer) as a STANDALONE embind wasm module. No OCCT, no tessellator, no manifold -- just
# src/fea, which the nanobind module compiles too, so browser and server write the same bytes.
#
# The numerics flags are part of the contract, not tuning: -ffp-contract=off forbids fusing a*b+c into
# one FMA (a different rounding), and there is deliberately no -ffast-math and no -mrelaxed-simd, so
# every op is a single IEEE-754 op and the results are bit-identical to the native build. -msimd128 is
# safe on that score: f32x4 mul/add round exactly like their scalar forms. The optimisation level is
# not set here: it comes from the Release flags in cmake/wasm_toolchain.cmake, like every other module.
if(BUILD_FEA_WASM)
    adacpp_embind_module(
        adacpp_fea
        OUTPUT_NAME adacpp_fea
        EXPORT_NAME createAdacppFea
        FS
        COMPILE_OPTIONS -msimd128 -ffp-contract=off
        SOURCES
            ${CMAKE_SOURCE_DIR}/src/fea/fea_wasm.cpp
            ${CMAKE_SOURCE_DIR}/src/fea/fea_arrays.cpp
            ${CMAKE_SOURCE_DIR}/src/fea/superpose.cpp
            ${CMAKE_SOURCE_DIR}/src/fea/derive.cpp
            ${CMAKE_SOURCE_DIR}/src/fea/artefact_io.cpp
            ${CMAKE_SOURCE_DIR}/src/fea/envelope.cpp
            ${CMAKE_SOURCE_DIR}/src/fea/field_ops.cpp
    )
    # nlohmann json.hpp (the JSON arguments) lives in the (wasm) conda env include.
    target_include_directories(adacpp_fea PRIVATE $ENV{CONDA_PREFIX}/include)
    return() # standalone target
endif()

# Convex-contact clash detection (coal + src/clash) as a STANDALONE embind wasm module. No OCCT, no
# tessellator, no file system: meshes in as typed arrays, contacts out as typed arrays. coal itself is
# the adacpp_clash static library from deps_coal.cmake, the one the nanobind module links.
if(BUILD_CLASH_WASM)
    adacpp_embind_module(
        adacpp_clash_wasm
        OUTPUT_NAME adacpp_clash
        EXPORT_NAME createAdacppClash
        SOURCES
            ${CMAKE_SOURCE_DIR}/src/clash/clash_wasm.cpp
            # findGlbContacts reads the viewer GLB: EXT_meshopt_compression decode + nlohmann json.
            ${CMAKE_SOURCE_DIR}/src/geom/neutral/ngeom_meshopt.cpp
            ${MESHOPT_SOURCES}
    )
    target_include_directories(
        adacpp_clash_wasm
        PRIVATE $ENV{CONDA_PREFIX}/include
    )
    target_link_libraries(adacpp_clash_wasm PRIVATE adacpp_clash)
    return() # standalone target
endif()

# 2D polygons with holes (booleans, offsetting, queries) as a STANDALONE embind wasm module: the
# adacpp_geom2d library on Clipper2 and nothing else -- the same C++ as adacpp.geom2d in Python.
# JS contract: the header of src/geom2d/geom2d_wasm.cpp and wasm-types/README.md.
if(BUILD_GEOM2D_WASM)
    # bad input -> a JS Error with the message (real EH)
    adacpp_embind_module(
        adacpp_geom2d_wasm
        OUTPUT_NAME adacpp_geom2d
        EXPORT_NAME createAdacppGeom2d
        SOURCES ${CMAKE_SOURCE_DIR}/src/geom2d/geom2d_wasm.cpp
    )
    target_link_libraries(adacpp_geom2d_wasm PRIVATE adacpp_geom2d)
    return() # standalone target
endif()

# Per-element mesh quality (scaled Jacobian, aspect ratio, inverted) as a STANDALONE embind wasm
# module, independent of Pyodide: mesh_quality.h is header-only arithmetic, so nothing else links.
# The browser's mesh inspector loads it next to the viewer; the worker runs the same code through
# adacpp.cad.mesh_quality. JS contract: wasm-types/README.md.
if(BUILD_MESHQ_WASM)
    # bad input -> a JS Error with the message (real EH); no fused multiply-add, so the arithmetic
    # rounds as the numpy reference and the native build do.
    adacpp_embind_module(
        adacpp_meshq
        OUTPUT_NAME adacpp_meshq
        EXPORT_NAME createAdacppMeshq
        COMPILE_OPTIONS -ffp-contract=off
        SOURCES ${CMAKE_SOURCE_DIR}/src/geom/neutral/meshq_wasm.cpp
    )
    return() # standalone target
endif()

# Prismatic extrusion expansion as a STANDALONE embind wasm module. The leanest of the set: the
# expander in ngeom_extrude.h is header-only, so this links no libtess2, no meshoptimizer, no
# manifold and no OCCT — just the arithmetic that turns a section table plus per-instance frames
# into vertex and index buffers. Section tables are prepared by whatever wrote the artefact; the
# browser only replays them.
if(BUILD_EXTRUDE_WASM)
    adacpp_embind_module(
        adacpp_extrude
        OUTPUT_NAME adacpp_extrude
        EXPORT_NAME createAdacppExtrude
        SOURCES ${CMAKE_SOURCE_DIR}/src/geom/neutral/extrude_wasm.cpp
    )
    return() # standalone target
endif()

# A Sesam SIN's record index (src/fea/sin_index.h) as a STANDALONE embind wasm module: the browser
# builds the index of a SIN from its local copy before the bake opens it, instead of walking the file
# in Pyodide. Reads through a host callback (no file system, no whole file in memory); zlib from
# emscripten's port for the index's compressed arrays.
if(BUILD_SIN_WASM)
    adacpp_embind_module(
        adacpp_sin
        OUTPUT_NAME adacpp_sin
        EXPORT_NAME createAdacppSin
        COMPILE_OPTIONS -sUSE_ZLIB=1
        LINK_OPTIONS -sUSE_ZLIB=1
        SOURCES
            ${CMAKE_SOURCE_DIR}/src/fea/sin_wasm.cpp
            ${CMAKE_SOURCE_DIR}/src/fea/sin_index.cpp
    )
    return() # standalone target
endif()

# The OCC-free GLB diff (summarise + match + removed overlay) as a STANDALONE embind wasm module —
# no OCCT, no pyodide, no tinygltf. Reuses the portable diff core (glb_diff_native.h's
# summarize_glb_buf, RAM-decode path) + meshoptimizer + nlohmann json. Takes two GLB buffers, returns
# the viewer-ops + a red overlay GLB, entirely in-browser (no worker job / server memory).
if(BUILD_GLB_DIFF_WASM)
    adacpp_embind_module(
        adacpp_glb_diff
        OUTPUT_NAME adacpp_glb_diff
        EXPORT_NAME createAdacppGlbDiff
        SOURCES
            ${CMAKE_SOURCE_DIR}/src/cad/glb_diff_wasm.cpp
            ${CMAKE_SOURCE_DIR}/src/geom/neutral/ngeom_meshopt.cpp
            ${MESHOPT_SOURCES}
    )
    # nlohmann json.hpp lives in the (wasm) conda env include — emscripten doesn't search it by default.
    target_include_directories(
        adacpp_glb_diff
        PRIVATE $ENV{CONDA_PREFIX}/include
    )
    return() # standalone target
endif()

# The OCC-free native STEP->GLB pipeline as a STANDALONE embind wasm module — no OCCT, no pyodide,
# no nanobind, no Python. Single-threaded (no -pthread, so no SharedArrayBuffer / COOP-COEP needed);
# streams the STEP from OPFS via WASMFS so multi-GB files never have to fit in the wasm heap.
if(BUILD_STEP_GLB_WASM)
    adacpp_embind_module(
        adacpp_step_glb
        OUTPUT_NAME adacpp_step_glb
        EXPORT_NAME createAdacppStepGlb
        GLB_SHARDS
        SOURCES
            ${CMAKE_SOURCE_DIR}/src/cad/cad_wasm.cpp
            ${CMAKE_SOURCE_DIR}/src/geom/neutral/ngeom_tessellate.cpp
            ${CMAKE_SOURCE_DIR}/src/geom/neutral/ngeom_boolean.cpp
            ${CMAKE_SOURCE_DIR}/src/geom/neutral/ngeom_meshopt.cpp
            ${LIBTESS2_SOURCES}
            ${MESHOPT_SOURCES}
    )
    target_link_libraries(adacpp_step_glb PRIVATE manifold)
    return() # standalone target; nothing else to configure
endif()

# The OCC-free native IFC->GLB pipeline as a STANDALONE embind wasm module — no OCCT, no pyodide, no
# ifcopenshell, no nanobind, no Python. The IFC counterpart of adacpp_step_glb: same neutral-geometry
# tessellation + GLB stack (ngeom + libtess2 + meshopt + manifold), IfcResolver front-end. Streams
# the IFC from OPFS via WASMFS so large files never have to fit the wasm heap.
if(BUILD_IFC_GLB_WASM)
    adacpp_embind_module(
        adacpp_ifc_glb
        OUTPUT_NAME adacpp_ifc_glb
        EXPORT_NAME createAdacppIfcGlb
        GLB_SHARDS
        SOURCES
            ${CMAKE_SOURCE_DIR}/src/cad/ifc_glb_wasm.cpp
            ${CMAKE_SOURCE_DIR}/src/geom/neutral/ngeom_tessellate.cpp
            ${CMAKE_SOURCE_DIR}/src/geom/neutral/ngeom_boolean.cpp
            ${CMAKE_SOURCE_DIR}/src/geom/neutral/ngeom_meshopt.cpp
            ${LIBTESS2_SOURCES}
            ${MESHOPT_SOURCES}
    )
    target_link_libraries(adacpp_ifc_glb PRIVATE manifold)
    return() # standalone target; nothing else to configure
endif()

# The OCC-free native B-rep WRITER (STEP→IFC + IFC→STEP) as a STANDALONE embind wasm module — no
# OCCT, no pyodide, no ifcopenshell, no nanobind, no Python. No tessellation (writers operate on the
# analytic NgeomRoot), so unlike the →GLB modules it needs NO libtess2 / meshopt / manifold. Shares one
# implementation with the nanobind module via brep_file_convert.h. Streams source from OPFS via WASMFS.
if(BUILD_BREP_WRITER_WASM)
    adacpp_embind_module(
        adacpp_brep_writer
        OUTPUT_NAME adacpp_brep_writer
        EXPORT_NAME createAdacppBrepWriter
        FS
        SOURCES ${CMAKE_SOURCE_DIR}/src/cad/brep_writer_wasm.cpp
    )
    return() # standalone target; nothing else to configure
endif()
