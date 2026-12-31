# The tests of the mesh cut (test_mesh_cut), and those of src/kernel, with the same sources as the native module
# (test_kernel, test_series, test_combine) and as targets without a CAD kernel (test_*_none, which link no OCCT). Driven by tests/cad/run.sh.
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

add_executable(test_mesh_cut test_mesh_cut.cpp)
target_link_libraries(test_mesh_cut PRIVATE meshes)

set(FLAGS
    ""
    CACHE STRING
    "compiler and linker flags for the tests and the layer"
)
separate_arguments(FLAGS)
target_compile_options(test_mesh_cut PRIVATE -g -Wall ${FLAGS})
target_link_options(test_mesh_cut PRIVATE ${FLAGS})
add_library(layer STATIC ${KERNEL_SOURCES})
target_compile_options(layer PUBLIC -g -Wall ${FLAGS})
target_link_options(layer PUBLIC ${FLAGS})
target_link_libraries(layer PUBLIC meshes)

# exact_kernel() is what the one or the other registers
add_library(with_occt STATIC ${KERNEL_OCCT_SOURCES})
target_include_directories(with_occt SYSTEM PRIVATE ${OpenCASCADE_INCLUDE_DIR})
target_compile_options(with_occt PRIVATE -Wno-deprecated-declarations)
target_link_libraries(with_occt PUBLIC layer TKBO TKShHealing)
add_library(with_none STATIC ${KERNEL_NONE_SOURCES})
target_link_libraries(with_none PUBLIC layer)

foreach(test test_kernel test_series test_combine)
    add_executable(${test} ${test}.cpp)
    target_link_libraries(${test} PRIVATE with_occt)
    add_executable(${test}_none ${test}.cpp)
    target_link_libraries(${test}_none PRIVATE with_none)
endforeach()
foreach(test test_kernel test_kernel_none) # the file readers find their neighbours by name only
    target_include_directories(
        ${test}
        PRIVATE ${ADACPP_ROOT}/src/geom/neutral ${ADACPP_ROOT}/src/cadit/step
    )
endforeach()
