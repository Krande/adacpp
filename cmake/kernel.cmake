# The layer between the project and the CAD kernels (src/kernel). A target takes KERNEL_SOURCES and one of the others,
# which decide what exact_kernel() is.
set(_kernel ${CMAKE_CURRENT_LIST_DIR}/../src/kernel)
set(KERNEL_SOURCES
    ${_kernel}/solid.cpp
    ${_kernel}/kernel.cpp
    ${_kernel}/cut.cpp
)
set(KERNEL_OCCT_SOURCES
    ${_kernel}/registration_occt.cpp
    ${_kernel}/occt/occt_kernel.cpp
    ${_kernel}/occt/to_occt.cpp
    ${_kernel}/occt/from_occt.cpp
)
set(KERNEL_NONE_SOURCES ${_kernel}/registration_none.cpp)
