# The tests of src/kernel, with the same sources as the native module (test_kernel) and as a target without a CAD
# kernel (test_kernel_none, which links no OCCT). Driven by tests/cad/run.sh.
cmake_minimum_required(VERSION 3.20)
project(adacpp_kernel_tests LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)

set(ADACPP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
set(MANIFOLD_CROSS_SECTION OFF CACHE BOOL "" FORCE)
include(${ADACPP_ROOT}/cmake/deps_manifold.cmake)
include(${ADACPP_ROOT}/cmake/kernel.cmake)
find_package(OpenCASCADE REQUIRED)
find_package(Threads REQUIRED)

# What the layer stands on, without FLAGS: instrumented, these take minutes to build.
file(GLOB LIBTESS2 ${ADACPP_ROOT}/third_party/libtess2/Source/*.c)
add_library(
    meshes
    STATIC
    ${ADACPP_ROOT}/src/geom/neutral/ngeom_tessellate.cpp
    ${ADACPP_ROOT}/src/geom/neutral/ngeom_boolean.cpp
    ${LIBTESS2}
)
target_include_directories(
    meshes
    PRIVATE
        ${ADACPP_ROOT}/third_party/libtess2/Include
        ${ADACPP_ROOT}/third_party/detria
)
target_compile_definitions(meshes PRIVATE ADACPP_HAVE_MANIFOLD NDEBUG)
target_link_libraries(meshes PUBLIC manifold Threads::Threads)

set(FLAGS
    ""
    CACHE STRING
    "compiler and linker flags for the tests and the layer"
)
separate_arguments(FLAGS)
add_library(layer STATIC ${KERNEL_SOURCES})
target_compile_options(layer PUBLIC -g -Wall ${FLAGS})
target_link_options(layer PUBLIC ${FLAGS})
target_link_libraries(layer PUBLIC meshes)

add_executable(test_kernel test_kernel.cpp ${KERNEL_OCCT_SOURCES})
target_include_directories(
    test_kernel
    SYSTEM
    PRIVATE ${OpenCASCADE_INCLUDE_DIR}
)
target_compile_options(test_kernel PRIVATE -Wno-deprecated-declarations)
target_link_libraries(test_kernel PRIVATE layer TKBO TKShHealing)
add_executable(test_kernel_none test_kernel.cpp ${KERNEL_NONE_SOURCES})
target_link_libraries(test_kernel_none PRIVATE layer)
