# Standalone build of the geom2d unit tests: the polygon core (src/geom2d) and the Clipper2 it sits
# on, nothing else. Clipper2 comes from the same place as in the main build -- manifold's
# cross-section dependency, through cmake/deps_manifold.cmake -- so the tests run the pinned copy.
# Only Clipper2 and adacpp_geom2d are compiled for test_geom2d; manifold itself is configured, not built.
# Driven by tests/geom2d/run.sh (native, or --wasm under node).
cmake_minimum_required(VERSION 3.20)
project(adacpp_geom2d_tests LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)

set(ADACPP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
include(${ADACPP_ROOT}/cmake/deps_manifold.cmake)

include(${ADACPP_ROOT}/cmake/geom2d.cmake)

add_executable(test_geom2d ${CMAKE_CURRENT_SOURCE_DIR}/test_geom2d.cpp)
target_link_libraries(test_geom2d PRIVATE adacpp_geom2d)
if(EMSCRIPTEN)
    target_compile_options(test_geom2d PRIVATE -fwasm-exceptions)
    target_link_options(
        test_geom2d
        PRIVATE
            -fwasm-exceptions
            -sALLOW_MEMORY_GROWTH=1
            # link at -O1 like the modules (cmake/wasm_toolchain.cmake): the binaryen paired with
            # emscripten 4.0.9 cannot run the wasm-opt pass a higher link level asks for
            -O1
    )
endif()
