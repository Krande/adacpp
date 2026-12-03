"""`import adacpp` must not load the gmsh library; only meshing may.

While the core extension (_ada_cpp_ext_impl) linked gmsh, the loader mapped libgmsh -- and ran its
static initialisers -- on every `import adacpp`. conda-forge's x86-64 gmsh builds can be compiled
for AVX2, so on a CPU that does not expose AVX that initialiser died with an illegal instruction and
took down every process importing adacpp, including ones that never mesh. gmsh now lives only in
_ada_cpp_gmsh_ext, which adacpp.fem imports on first call.

Each check runs in a fresh interpreter: pytest's own process may already have meshed.
"""

import subprocess
import sys
import textwrap

import pytest

# Lists the shared libraries mapped into the current process and prints the gmsh ones, one per line.
# The extension module itself is named _ada_cpp_gmsh_ext, so match on the library's basename prefix.
_LOADED_GMSH = textwrap.dedent(
    r"""
    import os, sys

    def loaded_libraries():
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.EnumProcessModules.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)
            ]
            psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
            proc = kernel32.GetCurrentProcess()
            needed = wintypes.DWORD()
            count = 1024
            while True:
                mods = (wintypes.HMODULE * count)()
                if not psapi.EnumProcessModules(proc, mods, ctypes.sizeof(mods), ctypes.byref(needed)):
                    raise ctypes.WinError()
                if needed.value <= ctypes.sizeof(mods):
                    break
                count = needed.value // ctypes.sizeof(wintypes.HMODULE) + 16
            names = []
            buf = ctypes.create_unicode_buffer(32768)
            for i in range(needed.value // ctypes.sizeof(wintypes.HMODULE)):
                if psapi.GetModuleFileNameExW(proc, mods[i], buf, len(buf)):
                    names.append(buf.value)
            return names
        if sys.platform == "darwin":
            import ctypes

            dyld = ctypes.CDLL(None)
            dyld._dyld_image_count.restype = ctypes.c_uint32
            dyld._dyld_get_image_name.restype = ctypes.c_char_p
            dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
            return [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
        with open("/proc/self/maps") as f:
            return sorted({line.split()[-1] for line in f if "/" in line})

    def loaded_gmsh():
        hits = []
        for path in loaded_libraries():
            base = os.path.basename(path).lower()
            if base.startswith("gmsh") or base.startswith("libgmsh"):
                hits.append(path)
        return hits
    """
)


def _run(body: str) -> str:
    script = _LOADED_GMSH + textwrap.dedent(body)
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, f"exit {proc.returncode}\nstdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-3000:]}"
    return proc.stdout


def test_import_and_geometry_do_not_load_gmsh(files_dir, tmp_path):
    stp = files_dir / "flat_plate_abaqus_10x10_m_wColors.stp"
    out = _run(
        f"""
        import adacpp, adacpp.cad, adacpp.fem
        assert not loaded_gmsh(), loaded_gmsh()
        # geometry-only work: OCCT tessellation, the STEP -> GLB converter, the legacy box mesher
        mesh = adacpp.cad.tessellate(adacpp.cad.make_box(1.0, 2.0, 3.0))
        if hasattr(adacpp, "cadit"):
            adacpp.cadit.conversion.stp_to_glb({str(stp)!r}, {str(tmp_path / "plate.glb")!r})
            adacpp.visit.get_box_mesh((0, 0, 0), (1, 1, 1))
        print("GMSH:", loaded_gmsh())
        """
    )
    assert "GMSH: []" in out, out


def test_meshing_loads_gmsh_and_still_works(tmp_path):
    import adacpp

    if not hasattr(adacpp, "fem"):
        pytest.skip("adacpp.fem is native-only")
    msh = tmp_path / "square.msh"
    out = _run(
        f"""
        import adacpp
        assert not loaded_gmsh(), loaded_gmsh()
        adacpp.fem.create_gmesh({str(msh)!r})
        from adacpp.fem import create_gmesh  # the old name still imports
        print("GMSH:", loaded_gmsh())
        """
    )
    assert "GMSH: []" not in out, f"meshing ran but no gmsh library is mapped: {out}"
    assert msh.stat().st_size > 0
