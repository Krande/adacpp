message(STATUS "Finding Gmsh library and include path")
if(WIN32)
    find_library(GMSH_LIB NAMES gmsh.dll.lib gmsh.lib gmsh)
else()
    find_library(GMSH_LIB gmsh)
endif()

if(NOT GMSH_LIB)
    message(FATAL_ERROR "Could not find libgmsh")
endif()

message(STATUS "Found Gmsh library: ${GMSH_LIB}")

find_path(GMSH_INC gmsh.h)
if(NOT GMSH_INC)
    message(FATAL_ERROR "Could not find gmsh.h")
endif()

# gmsh is deliberately NOT added to ADA_CPP_LINK_LIBS or to the global include path. Only the
# _ada_cpp_gmsh_ext module (cmake/build_python.cmake) links it, so `import adacpp` and every
# geometry-only path (STEP/IFC -> GLB, tessellation, NGEOM, the IFC writer) never load libgmsh and
# never run its static initialisers. conda-forge's x86-64 gmsh builds can be compiled for AVX2, and
# on a CPU that does not expose AVX that initialiser dies with an illegal instruction -- which,
# while the core extension linked gmsh, killed every process that merely imported adacpp.
