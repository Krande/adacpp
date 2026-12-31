# The layer between the project and the CAD kernels (src/kernel). A target takes KERNEL_SOURCES and one of the others,
# which decide what exact_kernel() is.
set(_kernel ${CMAKE_CURRENT_LIST_DIR}/../src/kernel)
set(KERNEL_SOURCES
    ${_kernel}/solid.cpp
    ${_kernel}/kernel.cpp
    ${_kernel}/cut.cpp
    ${_kernel}/cut_common.cpp
    ${_kernel}/series.cpp
    ${_kernel}/combine.cpp
)
set(KERNEL_OCCT_SOURCES
    ${_kernel}/registration_occt.cpp
    ${_kernel}/occt/occt_kernel.cpp
    ${_kernel}/occt/to_occt.cpp
    ${_kernel}/occt/round_face.cpp
    ${_kernel}/occt/from_occt.cpp
    ${_kernel}/occt/check_cut.cpp
    ${_kernel}/occt/valid.cpp
    ${_kernel}/occt/solids.cpp
    ${_kernel}/occt/volume.cpp
)
set(KERNEL_NONE_SOURCES ${_kernel}/registration_none.cpp)
