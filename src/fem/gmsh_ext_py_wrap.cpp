// _ada_cpp_gmsh_ext: the ONLY adacpp extension module that links the gmsh library (native builds).
//
// Kept apart from _ada_cpp_ext_impl so that `import adacpp` never loads libgmsh: the loader maps a
// linked library -- and runs its static initialisers -- when the importing module loads, whether or
// not anything meshes. adacpp.fem imports this module on first call instead.
#include "fem_py_wrap.h"

NB_MODULE(_ada_cpp_gmsh_ext, m) {
    gmsh_module(m);
}
