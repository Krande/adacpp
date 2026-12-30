# Manifold (Apache-2.0, github.com/elalish/manifold) — fast, robust mesh-boolean (CSG) kernel,
# the OCC-free CSG engine adopted by OpenSCAD + Blender. Used by the libtess2 path to boolean
# tessellated solid operands (ngeom_boolean.cpp). FetchContent like the wasm OCCT toolkits.
#
# Serial build (MANIFOLD_PAR off -> no TBB) for a dependency-light, wasm-safe library; tests and
# bindings off. The cross-section stays on (manifold's default) and always uses manifold's bundled
# Clipper2 (MANIFOLD_USE_BUILTIN_CLIPPER2), fetched at manifold's pinned commit and built as the
# static `Clipper2` target (alias Clipper2::Clipper2), which the 2D polygon library links
# (cmake/geom2d.cmake). Without it manifold prefers any installed Clipper2 package -- and installing
# adacpp installs this one -- so a reconfigure after an install switched to a different copy, with
# the target imported in manifold's directory scope only. With these options manifold needs nothing
# outside FetchContent.
include(FetchContent)
set(MANIFOLD_PAR OFF CACHE BOOL "" FORCE)
set(MANIFOLD_TEST OFF CACHE BOOL "" FORCE)
set(MANIFOLD_CBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_PYBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_JSBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_EXPORT OFF CACHE BOOL "" FORCE)
set(MANIFOLD_DEBUG OFF CACHE BOOL "" FORCE)
set(MANIFOLD_USE_BUILTIN_CLIPPER2 ON CACHE BOOL "" FORCE)
# A build dir configured before this pin may hold pkg-config's cached Clipper2_FOUND, which would make
# manifold skip the fetch even with the builtin option on.
unset(Clipper2_FOUND CACHE)

# Build Manifold STATIC + PIC so it bakes into the (shared) extension module — no runtime
# libmanifold.so dependency on native, and required for the wasm side module.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# manifold fetches Clipper2 itself, at a commit that its own version fixes: hence the same version for both copies.
include(${CMAKE_CURRENT_LIST_DIR}/source_cache.cmake)
adacpp_reuse_source(https://github.com/elalish/manifold.git v3.5.1 TAG v3.5.1)
adacpp_reuse_source(https://github.com/AngusJohnson/Clipper2.git for-manifold-v3.5.1)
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
# Clipper2 likewise (the 2D polygon library throws through it).
if(EMSCRIPTEN AND TARGET Clipper2)
    target_compile_options(
        Clipper2
        PRIVATE -fwasm-exceptions -sSUPPORT_LONGJMP=wasm
    )
endif()
