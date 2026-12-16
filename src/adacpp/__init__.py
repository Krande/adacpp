from . import _ada_cpp_ext_impl as _ext
from . import cad, fea, geom2d

__doc__ = "A module with drop-in replacement functions for ada-py written in c++ to improve performance."
__all__ = ["cad", "fea", "geom2d"]

# Native (non-wasm) builds register the OCCT/CGAL/IfcOpenShell-backed
# submodules. The wasm/pyodide build only ships the kernel-agnostic ``cad``
# surface, so guard the legacy facades on what the C++ extension actually
# exposes. ``fem`` is a pure-Python facade: its gmsh-backed extension
# (_ada_cpp_gmsh_ext) is imported on first call, so importing adacpp never
# loads gmsh.
if hasattr(_ext, "cadit"):
    from . import cadit, fem, geom, visit
    from .utils import do_this

    __all__ += ["cadit", "do_this", "fem", "geom", "visit"]
