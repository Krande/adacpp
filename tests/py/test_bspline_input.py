"""A B-spline whose numbers don't fit together costs a STEP or IFC file that face and no more.

The evaluator indexes the knots by the degree and the number of control points, and the knots are written
out as often as their multiplicities say, so such numbers used to end the process: a read past the end of
the knots, or gigabytes reserved for one multiplicity.
"""

import json
import pathlib
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")

NAMES = {".stp": "step", ".ifc": "ifc"}

CONVERT = """
import sys

if sys.platform == "linux":  # macOS refuses the limit, Windows has no resource module
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
from adacpp import cad

convert = cad.stream_step_to_glb if sys.argv[1].endswith(".stp") else cad.stream_ifc_to_glb
print("written:", convert(sys.argv[1], sys.argv[2], meshopt=False, num_threads=1))
"""

# (degree, multiplicities, knots) in u of a bicubic patch with 4 x 4 control points.
WHOLE = ("3", "(4,4)", "(0.,1.)")
DAMAGED = {
    "no knots": ("3", "()", "()"),
    "degree 3000000": ("3000000", "(4,4)", "(0.,1.)"),
    "multiplicity 2000000000": ("3", "(4,2000000000)", "(0.,1.)"),
    "too few multiplicities": ("3", "(4)", "(0.,1.)"),
}


def write_model(path, u):
    """Two solids of one face each: a unit square at x = 5 to 6, and a raised patch over x = 0 to 1."""
    step = path.suffix == ".stp"
    lines = []

    def add(step_type, ifc_type, args):
        lines.append(f"{step_type}('',{args})" if step else f"{ifc_type}({args})")
        return f"#{len(lines)}"

    def point(x, y, z):
        return add("CARTESIAN_POINT", "IFCCARTESIANPOINT", f"({x:.9f},{y:.9f},{z:.9f})")

    def solid(name, surface, corners):
        loop = add("POLY_LOOP", "IFCPOLYLOOP", f"({','.join(point(*c) for c in corners)})")
        bound = add("FACE_OUTER_BOUND", "IFCFACEOUTERBOUND", f"{loop},.T.")
        face = add("ADVANCED_FACE", "IFCADVANCEDFACE", f"({bound}),{surface},.T.")
        shell = add("CLOSED_SHELL", "IFCCLOSEDSHELL", f"({face})")
        if step:
            lines.append(f"MANIFOLD_SOLID_BREP('{name}',{shell})")
            return
        brep = add("", "IFCADVANCEDBREP", shell)
        body = add("", "IFCSHAPEREPRESENTATION", f"$,'Body','AdvancedBrep',({brep})")
        shape = add("", "IFCPRODUCTDEFINITIONSHAPE", f"$,$,({body})")
        lines.append(f"IFCMEMBER('0{name:0<21}',$,'{name}',$,$,$,{shape},$,$)")

    z = add("DIRECTION", "IFCDIRECTION", "(0.,0.,1.)")
    x = add("DIRECTION", "IFCDIRECTION", "(1.,0.,0.)")
    axes = add("AXIS2_PLACEMENT_3D", "IFCAXIS2PLACEMENT3D", f"{point(5, 0, 0)},{z},{x}")
    solid("square", add("PLANE", "IFCPLANE", axes), [(5, 0, 0), (6, 0, 0), (6, 1, 0), (5, 1, 0)])

    rows = [[point(i / 3, j / 3, 0.4 if i in (1, 2) and j in (1, 2) else 0) for j in range(4)] for i in range(4)]
    grid = ",".join(f"({','.join(row)})" for row in rows)
    degree, mults, knots = u
    patch = add(
        "B_SPLINE_SURFACE_WITH_KNOTS",
        "IFCBSPLINESURFACEWITHKNOTS",
        f"{degree},3,({grid}),.UNSPECIFIED.,.F.,.F.,.F.,{mults},(4,4),{knots},(0.,1.),.UNSPECIFIED.",
    )
    solid("patch", patch, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])

    schema = "AP242" if step else "IFC4"
    data = "".join(f"#{i}={line};\n" for i, line in enumerate(lines, 1))
    path.write_text(
        f"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('{schema}'));\nENDSEC;\nDATA;\n{data}ENDSEC;\nEND-ISO-10303-21;\n"
    )


def positions(path):
    """Every vertex of a GLB written without meshopt, (n, 3)."""
    b = pathlib.Path(path).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, data = json.loads(b[20 : 20 + n]), b[28 + n :]
    out = []
    for p in (p for m in j["meshes"] for p in m["primitives"]):
        a = j["accessors"][p["attributes"]["POSITION"]]
        start = j["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        out.append(np.frombuffer(data, np.float32, 3 * a["count"], start).reshape(-1, 3))
    return np.concatenate(out)


def convert(tmp_path, suffix, u):
    source, target = tmp_path / f"model{suffix}", tmp_path / "model.glb"
    write_model(source, u)
    p = subprocess.run(
        [sys.executable, "-c", CONVERT, str(source), str(target)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
    return int(p.stdout.split("written:")[1]), positions(target)


@pytest.mark.parametrize("suffix", [".stp", ".ifc"])
def test_whole_patch_is_written(tmp_path, suffix):
    written, points = convert(tmp_path, suffix, WHOLE)
    assert written == 2
    patch = points[points[:, 0] < 4]
    x, y, z = patch.astype(float).T
    np.testing.assert_allclose(z, 3.6 * x * (1 - x) * y * (1 - y), atol=1e-6)
    assert z.max() > 0.2


@pytest.mark.parametrize("u", DAMAGED.values(), ids=DAMAGED)
@pytest.mark.parametrize("suffix", [".stp", ".ifc"])
def test_damaged_patch_leaves_the_other_solid(tmp_path, suffix, u):
    written, points = convert(tmp_path, suffix, u)
    assert written == 1
    np.testing.assert_allclose([points.min(axis=0), points.max(axis=0)], [[5, 0, 0], [6, 1, 0]], atol=1e-6)


@pytest.mark.parametrize("mults", ["(4,3)", "(4,6)"])
@pytest.mark.parametrize("source, target", [(".stp", ".stp"), (".stp", ".ifc"), (".ifc", ".stp")])
def test_a_patch_is_written_with_its_whole_knots(tmp_path, source, target, mults):
    """Without its last knot, or with some more, it is read as the whole one is; other readers count the knots."""
    given, out = tmp_path / f"given{source}", tmp_path / f"written{target}"
    write_model(given, ("3", mults, "(0.,1.)"))
    convert_file = getattr(cad, f"stream_{NAMES[source]}_to_{NAMES[target]}")
    convert_file(str(given), str(out))
    (patch,) = re.findall(r"B_?SPLINE_?SURFACE_?WITH_?KNOTS\(.*\)", out.read_text().upper())
    assert "(4,4),(4,4),(0.,1.),(0.,1.)" in patch
