# Manifold (Apache-2.0, github.com/elalish/manifold) — fast, robust mesh-boolean (CSG) kernel,
# the OCC-free CSG engine adopted by OpenSCAD + Blender. Used by the libtess2 path to boolean
# tessellated solid operands (ngeom_boolean.cpp). FetchContent like the wasm OCCT toolkits.
#
# Serial build (MANIFOLD_PAR off -> no TBB) for a dependency-light, wasm-safe library; tests and
# bindings off. The cross-section stays on (manifold's default): it fetches Clipper2 at a pinned
# commit and builds it as the static `Clipper2` target, which the 2D polygon library uses
# (cmake/geom2d.cmake). With these options manifold needs nothing outside FetchContent.
include(FetchContent)
set(MANIFOLD_PAR OFF CACHE BOOL "" FORCE)
set(MANIFOLD_TEST OFF CACHE BOOL "" FORCE)
set(MANIFOLD_CBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_PYBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_JSBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_EXPORT OFF CACHE BOOL "" FORCE)
set(MANIFOLD_DEBUG OFF CACHE BOOL "" FORCE)

# Build Manifold STATIC + PIC so it bakes into the (shared) extension module — no runtime
# libmanifold.so dependency on native, and required for the wasm side module.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

FetchContent_Declare(
    manifold
    GIT_REPOSITORY https://github.com/elalish/manifold.git
    GIT_TAG v3.5.1
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(manifold)

if(EMSCRIPTEN AND TARGET manifold)
    # Every TU in the wasm link must agree on the EH / longjmp model (see wasm_occt.cmake);
    # Manifold's own translation units need the same flags as the adacpp module.
    target_compile_options(
        manifold
        PRIVATE -fwasm-exceptions -sSUPPORT_LONGJMP=wasm
    )
endif()
if(EMSCRIPTEN AND TARGET Clipper2)
    target_compile_options(
        Clipper2
        PRIVATE -fwasm-exceptions -sSUPPORT_LONGJMP=wasm
    )
endif()
