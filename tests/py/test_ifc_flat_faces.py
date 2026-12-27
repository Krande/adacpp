"""Flat faces of IFC solids that state no plane: IfcFace, IfcIndexedPolygonalFace and triangles.

Their plane follows from their outer loop alone. The records of a file must carry that plane, since whoever reads
them (a mesh writer, a STEP or IFC writer, Python) has nothing else to go by. Each solid is written as IFC text
here, and volume, box and the side the faces look to are compared with the points themselves, both straight from
the file and through the records.
"""

from __future__ import annotations

import json
import math
import struct

import numpy as np
import pytest
from ngeom_blob import FACE_SURFACE, PLACEMENT3, PLANE

from adacpp import cad

CUBE = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
CUBE_FACES = [[(0, 2, 3, 1)], [(4, 5, 7, 6)], [(0, 1, 5, 4)], [(2, 6, 7, 3)], [(0, 4, 6, 2)], [(1, 3, 7, 5)]]


def _prism(outline, hole=(), depth=1.0):
    """A prism over a counter-clockwise outline, with a hole through it: points and faces (outer loop, holes)."""
    n, m = len(outline), len(hole)
    pts = [(x, y, z) for ring in (outline, hole) for z in (0.0, depth) for x, y in ring]
    lo, hi = range(n), range(n, 2 * n)
    faces = [[tuple(reversed(lo))], [tuple(hi)]]
    faces += [[(i, (i + 1) % n, n + (i + 1) % n, n + i)] for i in range(n)]
    if m:
        a, b = 2 * n, 2 * n + m
        faces[0].append(tuple(range(a, a + m)))
        faces[1].append(tuple(reversed(range(b, b + m))))
        faces += [[(a + (i + 1) % m, a + i, b + i, b + (i + 1) % m)] for i in range(m)]
    return pts, faces


def _tilted(pts):
    a, b = math.radians(33), math.radians(57)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    return np.asarray(pts, float) @ (rz @ rx).T


SQUARE = [(0, 0), (4, 0), (4, 4), (0, 4)]
HOLED = _prism(SQUARE, hole=[(1, 1), (3, 1), (3, 3), (1, 3)])
CONCAVE = _prism([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)])
# the first three corners of the outline are on one line
IN_LINE = _prism([(0, 0), (1, 0), (2, 0), (4, 0), (4, 4), (0, 4)])
# a cube of 3 with a cube of 1 left out of its middle, whose faces look into the cavity
HOLLOW = (
    [*np.multiply(CUBE, 3.0), *np.add(CUBE, 1.0)],
    [*CUBE_FACES, *([tuple(8 + k for k in reversed(f[0]))] for f in CUBE_FACES)],
)
BENT = [p if i != 7 else (1, 1, 1.0005) for i, p in enumerate(CUBE)]
VERY_BENT = [p if i != 7 else (1, 1, 1.2) for i, p in enumerate(CUBE)]

# name: (points, faces, volume, tolerance of the volume)
SOLIDS = {
    "raised": (np.add(CUBE, (0, 0, 3)), CUBE_FACES, 1.0, 1e-5),
    "tilted": (_tilted(CUBE) + (5, -7, 11), CUBE_FACES, 1.0, 1e-5),
    # the mesh holds 32-bit floats, a quarter of a unit at 3e6
    "far": (np.multiply(CUBE, 1000.0) + (4e5, 3e6, 70), CUBE_FACES, 1e9, 1e-3),
    "far_tilted": (_tilted(np.multiply(CUBE, 1000.0)) + (4e5, 3e6, 70), CUBE_FACES, 1e9, 1e-3),
    "holed": (_tilted(HOLED[0]) + (0, 0, 9), HOLED[1], 12.0, 1e-5),
    "concave": (_tilted(CONCAVE[0]) + (0, 0, 9), CONCAVE[1], 7.0, 1e-5),
    "in_line": (_tilted(IN_LINE[0]) + (0, 0, 9), IN_LINE[1], 16.0, 1e-5),
    "hollow": (_tilted(HOLLOW[0]) + (0, 0, 9), HOLLOW[1], 26.0, 1e-5),
    # The three faces at a raised corner are seen as a prism with a slanted top: which diagonal a
    # bent face is folded along is free, so the volume lies within a sixth of the bend either way.
    "bent": (_tilted(BENT) + (0, 0, 9), CUBE_FACES, 1.0 + 0.0005 / 4, 0.0005 / 6),
    "very_bent": (_tilted(VERY_BENT) + (0, 0, 9), CUBE_FACES, 1.0 + 0.2 / 4, 0.2 / 6),
    "very_bent_downwards": (np.multiply(VERY_BENT, (1, -1, -1)) + (0, 0, 9), CUBE_FACES, 1.0 + 0.2 / 4, 0.2 / 6),
}
# too small for the 32-bit floats of a mesh out there, but not for a record
FAR_SMALL = (_tilted(np.multiply(CUBE, 0.01)) + (4e5, 3e6, 70), CUBE_FACES)

# how a mapped item places the solid: the scale along each axis, below 0 for a mirror
SCALES = {"mirrored": (-1, 1, 1), "stretched": (2, 3, 0.5), "mirrored_and_stretched": (2, 3, -0.5)}
AXES = _tilted(np.eye(3))
MOVE = (3, -4, 5)


# what a mesh can be made as, and the relative error of a coordinate there: 32-bit floats, or six digits as text
DIGITS = {"direct_glb": 1e-7, "glb": 1e-7, "stl": 1e-7, "obj": 5e-6}


def _triangles(faces):
    return [[(f[0][0], f[0][i], f[0][i + 1])] for f in faces for i in range(1, len(f[0]) - 1)]


def _xyz(p) -> str:
    return "(" + ",".join(f"{float(v):.12f}" for v in p) + ")"


def _ids(ids) -> str:
    return "(" + ",".join(f"#{i}" for i in ids) + ")"


def _placed(pts, scale):
    """The points under the placement that `_ifc` writes for `scale`."""
    return np.asarray(pts, float) * scale @ AXES + MOVE


def _ifc(path, pts, faces, form="brep", turned=False, scale=None):
    """The solid as an IFC file. `turned`: every loop is stored the other way round, with Orientation .F.
    `form`: "shells" is a surface model with a shell for every six faces. `scale`: the solid is a mapped item under an operator with these scales.
    """
    head = [
        "#1=IFCPROJECT('0Pj0000000000000000001',$,'p',$,$,$,$,(#4),#2);",
        "#2=IFCUNITASSIGNMENT((#3));",
        "#3=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);",
        "#4=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#5,$);",
        "#5=IFCAXIS2PLACEMENT3D(#6,$,$);",
        "#6=IFCCARTESIANPOINT((0.,0.,0.));",
        "#7=IFCLOCALPLACEMENT($,#5);",
        "#8=IFCBUILDINGELEMENTPROXY('0Pr0000000000000000001',$,'solid',$,$,#7,#9,$,$);",
        "#9=IFCPRODUCTDEFINITIONSHAPE($,$,(#10));",
    ]
    lines, body = [], 20

    def add(text) -> int:
        lines.append(f"#{body + len(lines) + 1}={text};")
        return body + len(lines)

    if form in ("brep", "shells"):
        corners = [add(f"IFCCARTESIANPOINT({_xyz(p)})") for p in pts]
        ids = []
        for face in faces:
            bounds = []
            for i, loop in enumerate(face):
                poly = add(f"IFCPOLYLOOP({_ids(corners[k] for k in (reversed(loop) if turned else loop))})")
                kind = "IFCFACEBOUND" if i else "IFCFACEOUTERBOUND"
                bounds.append(add(f"{kind}(#{poly},{'.F.' if turned else '.T.'})"))
            # the outer bound is told by its type, not by its place
            ids.append(add(f"IFCFACE({_ids(reversed(bounds))})"))
        if form == "brep":
            shells = [add(f"IFCCLOSEDSHELL({_ids(ids)})")]
            item, kind = f"IFCFACETEDBREP(#{shells[0]})", "Brep"
        else:
            shells = [add(f"IFCCLOSEDSHELL({_ids(ids[i : i + 6])})") for i in range(0, len(ids), 6)]
            item, kind = f"IFCSHELLBASEDSURFACEMODEL({_ids(shells)})", "SurfaceModel"
    else:
        coords = add("IFCCARTESIANPOINTLIST3D((" + ",".join(_xyz(p) for p in pts) + "))")
        rows = ["(" + ",".join(str(k + 1) for k in face[0]) + ")" for face in faces]
        kind = "Tessellation"
        if form == "polygons":
            ids = [add(f"IFCINDEXEDPOLYGONALFACE({r})") for r in rows]
            item = f"IFCPOLYGONALFACESET(#{coords},.T.,{_ids(ids)},$)"
        else:
            item = f"IFCTRIANGULATEDFACESET(#{coords},$,.T.,({','.join(rows)}),$)"
    shown = body
    if scale:
        mapped = add(f"IFCSHAPEREPRESENTATION(#4,'Body','{kind}',(#{body}))")
        source = add(f"IFCREPRESENTATIONMAP(#5,#{mapped})")
        x, y, z = (add(f"IFCDIRECTION({_xyz(a * np.sign(k))})") for a, k in zip(AXES, scale))
        a, b, c = (abs(float(k)) for k in scale)
        at = add(f"IFCCARTESIANPOINT({_xyz(MOVE)})")
        operator = f"IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM(#{x},#{y},#{at},{a},#{z},{b},{c})"
        shown, kind = add(f"IFCMAPPEDITEM(#{source},#{add(operator)})"), "MappedRepresentation"
    head += [f"#10=IFCSHAPEREPRESENTATION(#4,'Body','{kind}',(#{shown}));", f"#{body}={item};"]
    path.write_text(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','',(''),(''),'','','');\n"
        "FILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n" + "\n".join(head + lines) + "\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    return path


def _records(path) -> list[bytes]:
    return [bytes(blob) for blob, _meta in cad.IfcNgeomStream(str(path))]


def _planes(blob: bytes) -> list[tuple[np.ndarray, np.ndarray]]:
    """Origin and normal, on the face's side, of every face's plane, in the order of the faces."""
    recs, at = [], 16
    for _ in range(struct.unpack_from("<i", blob, 12)[0]):
        tag, size = struct.unpack_from("<ii", blob, at)
        recs.append((tag, blob[at + 8 : at + 8 + size]))
        at += 8 + size
    out = []
    for tag, data in recs:
        if tag != FACE_SURFACE:
            continue
        surface, same_sense = struct.unpack_from("<ii", data)
        assert recs[surface][0] == PLANE
        place = recs[struct.unpack("<i", recs[surface][1])[0]]
        assert place[0] == PLACEMENT3
        v = struct.unpack("<9d", place[1])
        out.append((np.array(v[:3]), np.array(v[3:6]) * (1 if same_sense else -1)))
    return out


def _stl(path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    raw = np.frombuffer(data, np.dtype([("v", "<f4", (4, 3)), ("a", "<u2")]), n, 84)["v"].astype(float)
    return raw[:, 1:], raw[:, 0]


def _obj(path) -> tuple[np.ndarray, None]:
    rows = [line.split() for line in path.read_text().splitlines()]
    v = np.array([r[1:4] for r in rows if r and r[0] == "v"], float)
    f = np.array([[int(c.split("/")[0]) - 1 for c in r[1:4]] for r in rows if r and r[0] == "f"])
    return v[f], None


def _glb(path) -> tuple[np.ndarray, None]:
    data = path.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc, blob = json.loads(data[20 : 20 + size]), data[28 + size :]

    def array(i):
        acc = doc["accessors"][i]
        view = doc["bufferViews"][acc["bufferView"]]
        kind = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[acc["componentType"]]
        width = 3 if acc["type"] == "VEC3" else 1
        at = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        assert view.get("byteStride", 0) in (0, width * np.dtype(kind).itemsize)
        return np.frombuffer(blob, kind, acc["count"] * width, at).reshape(-1, width)

    out = []

    def walk(i, m):
        node = doc["nodes"][i]
        if "matrix" in node:
            m = m @ np.reshape(node["matrix"], (4, 4)).T
        assert not {"translation", "rotation", "scale"} & set(node)
        for prim in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            v = array(prim["attributes"]["POSITION"]) @ m[:3, :3].T + m[:3, 3]
            out.append(v[array(prim["indices"]).ravel()].reshape(-1, 3, 3))
        for child in node.get("children", ()):
            walk(child, m)

    for i in doc["scenes"][0]["nodes"]:
        walk(i, np.eye(4))
    return np.concatenate(out), None


def _mesh(ifc, how, tmp_path) -> tuple[np.ndarray, np.ndarray | None]:
    if how == "direct_glb":
        out = tmp_path / "direct.glb"
        cad.stream_ifc_to_glb(str(ifc), str(out), meshopt=False)
        return _glb(out)
    records = [(meta.id, bytes(blob), None, meta.transforms) for blob, meta in cad.IfcNgeomStream(str(ifc))]
    out = tmp_path / f"records.{how}"
    if how == "glb":
        cad.stream_ngeom_to_glb(records, str(out), meshopt=False)
        return _glb(out)
    cad.stream_ngeom_to_mesh(records, str(out), how)
    return _stl(out) if how == "stl" else _obj(out)


def _check(tri, normals, pts, volume, tol, digits=1e-7):
    """`digits`: the relative error of a coordinate in the file."""
    pts = np.asarray(pts, float)
    near = max(1e-5, np.abs(pts).max() * digits)
    tol = max(tol * volume, 6 * near * np.ptp(pts, axis=0).max() ** 2)
    a, b, c = (tri[:, k] - pts.mean(axis=0) for k in range(3))
    side = np.cross(b - a, c - a)
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 == pytest.approx(volume, abs=tol)
    np.testing.assert_allclose(tri.reshape(-1, 3).min(axis=0), pts.min(axis=0), atol=near)
    np.testing.assert_allclose(tri.reshape(-1, 3).max(axis=0), pts.max(axis=0), atol=near)
    # a mesh of the faces adds no point of its own
    corners = tri.reshape(-1, 3)
    assert max(np.abs(pts - p).max(axis=1).min() for p in corners) <= near
    if normals is not None:
        assert (np.einsum("ij,ij->i", side, normals) >= 0).all()


@pytest.mark.parametrize("how", DIGITS)
@pytest.mark.parametrize("name", SOLIDS)
def test_mesh_of_a_faceted_brep(name, how, tmp_path):
    pts, faces, volume, tol = SOLIDS[name]
    _check(*_mesh(_ifc(tmp_path / "a.ifc", pts, faces), how, tmp_path), pts, volume, tol, DIGITS[how])


@pytest.mark.parametrize("how", DIGITS)
@pytest.mark.parametrize(
    "name, form",
    [(n, "polygons") for n in SOLIDS if n != "holed"]
    # a fan of triangles does not fill the other outlines
    + [(n, "triangles") for n in SOLIDS if n not in ("holed", "concave", "in_line")],
)
def test_mesh_of_a_face_set(name, form, how, tmp_path):
    pts, faces, volume, tol = SOLIDS[name]
    if form == "triangles":
        faces = _triangles(faces)
    _check(*_mesh(_ifc(tmp_path / "a.ifc", pts, faces, form), how, tmp_path), pts, volume, tol, DIGITS[how])


@pytest.mark.parametrize("form, turned", [("brep", False), ("brep", True), ("polygons", False), ("triangles", False)])
@pytest.mark.parametrize("name", [n for n in (*SOLIDS, "far_small") if n != "holed"])
def test_plane_in_the_records(name, form, turned, tmp_path):
    """Every corner of a face is on the plane of its record, whose normal looks out of the solid."""
    pts, faces = SOLIDS[name][:2] if name in SOLIDS else FAR_SMALL
    pts = np.asarray(pts, float)
    if form == "triangles":
        faces = [f for f in _triangles(faces) if len(set(f[0])) == 3]
    (blob,) = _records(_ifc(tmp_path / "a.ifc", pts, faces, form, turned))
    planes = _planes(blob)
    assert len(planes) == len(faces)
    size = np.ptp(pts, axis=0).max()
    off = {"bent": 0.0005, "very_bent": 0.2, "very_bent_downwards": 0.2}.get(name, 1e-9 * np.abs(pts).max())
    for (origin, normal), face in zip(planes, faces):
        loop = pts[list(face[0])]
        area = sum(np.cross(p - loop[0], q - loop[0]) for p, q in zip(loop, np.roll(loop, -1, axis=0))) / 2
        if np.linalg.norm(area) < 1e-9 * size**2:
            continue  # three corners on one line
        assert np.abs((loop - origin) @ normal).max() <= off
        assert normal @ area / np.linalg.norm(area) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("how", DIGITS)
@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize(
    "name, form",
    [("raised", "brep"), ("raised", "polygons"), ("raised", "triangles"), ("tilted", "brep"), ("holed", "brep")]
    + [("concave", "polygons"), ("hollow", "brep")],
)
def test_mesh_of_a_scaled_or_mirrored_body(name, form, scale, how, tmp_path):
    """The plane is the body's, before its placement: the mesh takes the scale, and its faces still look outwards."""
    pts, faces, volume, tol = SOLIDS[name]
    if form == "triangles":
        faces = _triangles(faces)
    by = SCALES[scale]
    ifc = _ifc(tmp_path / "a.ifc", pts, faces, form, scale=by)
    _check(*_mesh(ifc, how, tmp_path), _placed(pts, by), volume * abs(np.prod(by)), tol, DIGITS[how])


@pytest.mark.parametrize("turned", [False, True])
def test_plane_of_a_face_with_a_hole(turned, tmp_path):
    test_plane_in_the_records("holed", "brep", turned, tmp_path)


@pytest.mark.parametrize("turned", [False, True])
def test_planes_of_a_cavity_in_a_shell_of_its_own(turned, tmp_path):
    test_plane_in_the_records("hollow", "shells", turned, tmp_path)


@pytest.mark.parametrize("name", ["raised", "tilted", "far", "holed", "concave"])
def test_mesh_against_ifcopenshell(name, tmp_path):
    ios = pytest.importorskip("ifcopenshell")
    geom = pytest.importorskip("ifcopenshell.geom")
    pts, faces, _volume, tol = SOLIDS[name]
    path = _ifc(tmp_path / "a.ifc", pts, faces)
    f = ios.open(str(path))
    shape = geom.create_shape(geom.settings(), f.by_type("IfcBuildingElementProxy")[0])
    v = np.reshape(shape.geometry.verts, (-1, 3))[np.reshape(shape.geometry.faces, (-1, 3))]
    mid = np.asarray(pts, float).mean(axis=0)
    a, b, c = (v[:, k] - mid for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    _check(*_mesh(path, "stl", tmp_path), pts, volume, tol)


def test_corners_on_one_line(tmp_path):
    """A face without area gets a plane that holds its corners. It is no triangle, and costs the others nothing."""
    pts = _tilted([*np.add(CUBE, (0, 0, 3)), (0.5, 0, 3)])
    ifc = _ifc(tmp_path / "a.ifc", pts, [*CUBE_FACES, [(0, 8, 1)]])
    (blob,) = _records(ifc)
    origin, normal = _planes(blob)[-1]
    assert np.linalg.norm(normal) == pytest.approx(1.0)
    assert np.abs((pts[[0, 8, 1]] - origin) @ normal).max() < 1e-9
    for how in ("direct_glb", "stl"):
        _check(*_mesh(ifc, how, tmp_path), pts, 1.0, 1e-5)


@pytest.mark.parametrize("name", ["raised", "tilted", "holed", "concave", "in_line"])
def test_ifc_written_from_the_records(name, tmp_path):
    ios = pytest.importorskip("ifcopenshell")
    pts, faces, volume, tol = SOLIDS[name]
    records = [("s", blob) for blob in _records(_ifc(tmp_path / "a.ifc", pts, faces))]
    out = tmp_path / "b.ifc"
    cad.stream_ngeom_to_ifc(records, str(out))
    for face in ios.open(str(out)).by_type("IfcAdvancedFace"):
        place = face.FaceSurface.Position
        origin, normal = np.array(place.Location.Coordinates), np.array(place.Axis.DirectionRatios)
        for bound in face.Bounds:
            corners = np.array([p.Coordinates for p in bound.Bound.Polygon])
            assert np.abs((corners - origin) @ normal).max() < 1e-6
    _check(*_mesh(out, "stl", tmp_path), pts, volume, tol)


@pytest.mark.parametrize("name", SOLIDS)
def test_step_written_from_the_records(name, tmp_path):
    pts, faces, volume, tol = SOLIDS[name]
    records = [("s", blob) for blob in _records(_ifc(tmp_path / "a.ifc", pts, faces))]
    cad.stream_ngeom_to_step(records, str(tmp_path / "b.stp"))
    cad.stream_step_to_mesh(str(tmp_path / "b.stp"), str(tmp_path / "b.stl"), "stl")
    _check(*_stl(tmp_path / "b.stl"), pts, volume, tol)


def _check_step(path, pts, faces, volume, tol):
    """One solid of plane faces, by OCC and by the native reader."""
    shapes = [s.shape for s in cad.read_step_shapes(path.read_bytes())]
    assert all(cad.is_valid(s) for s in shapes)
    assert [len(cad.solids(s)) for s in shapes] == [1]
    assert len(cad.faces(shapes[0])) == len(faces)
    # OCC keeps coordinates as 64-bit floats, but the volume is a sum of parts as large as the distance
    assert cad.volume(shapes[0]) == pytest.approx(volume, abs=tol * volume)
    cad.stream_step_to_mesh(str(path), str(path) + ".stl", "stl")
    _check(*_stl(path.with_name(path.name + ".stl")), pts, volume, tol)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("name", SOLIDS)
def test_step_written_from_ifc(name, turned, tmp_path):
    pts, faces, volume, tol = SOLIDS[name]
    out = tmp_path / "b.stp"
    cad.stream_ifc_to_step(str(_ifc(tmp_path / "a.ifc", pts, faces, turned=turned)), str(out))
    assert ("BREP_WITH_VOIDS(" in out.read_text()) == (name == "hollow")
    _check_step(out, pts, faces, volume, tol)


@pytest.mark.parametrize("scale", [None, *SCALES])
def test_step_of_a_cavity_in_a_shell_of_its_own(scale, tmp_path):
    """Two shells of one surface model: each inner face keeps its plane and its side, so the cavity is taken out."""
    pts, faces, volume, tol = SOLIDS["hollow"]
    by = SCALES.get(scale)
    ifc = _ifc(tmp_path / "a.ifc", pts, faces, "shells", scale=by)
    out = tmp_path / "b.stp"
    cad.stream_ifc_to_step(str(ifc), str(out))
    assert "BREP_WITH_VOIDS(" in out.read_text()
    if by:
        pts, volume = _placed(pts, by), volume * abs(np.prod(by))
    _check_step(out, pts, faces, volume, tol)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("name", ["raised", "tilted", "holed", "concave", "hollow"])
def test_step_written_from_ifc_of_a_scaled_or_mirrored_body(name, scale, tmp_path):
    pts, faces, volume, tol = SOLIDS[name]
    by = SCALES[scale]
    out = tmp_path / "b.stp"
    cad.stream_ifc_to_step(str(_ifc(tmp_path / "a.ifc", pts, faces, scale=by)), str(out))
    _check_step(out, _placed(pts, by), faces, volume * abs(np.prod(by)), tol)
