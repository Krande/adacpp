"""gmsh-backed helpers.

These live in their own extension module (``adacpp._ada_cpp_gmsh_ext``), the only adacpp module
that links the gmsh library. It is imported on first call, so ``import adacpp`` (and
``import adacpp.fem``) never loads gmsh -- only meshing does.
"""


def _gmsh_ext():
    from . import _ada_cpp_gmsh_ext

    return _ada_cpp_gmsh_ext


def create_gmesh(filename: str) -> None:
    """Mesh a unit square with gmsh and write it to ``filename`` (loads gmsh on first use)."""
    _gmsh_ext().create_gmesh(filename)


__all__ = ["create_gmesh"]
