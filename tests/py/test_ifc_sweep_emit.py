"""A swept solid written to IFC keeps its section.

The NGEOM -> IFC emitter wrote EVERY sweep as an IfcSweptDiskSolid, radius = the distance of the
profile's first point from its centroid: a 40 x 420 mm flat bar swept along a bent path came back as a
round bar of radius 211 mm (eight times the volume). Now a disk/annulus profile is a swept disk, any
other profile whose stations follow one fixed reference direction is an
IfcFixedReferenceSweptAreaSolid (read back by IfcResolver to the same sweep), whether its frames use
chord-estimated or exact path tangents, and a sweep that twists off any fixed reference is kept as an
IfcFacetedBrep of its stations instead of dropped or written wrong.
"""

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")

PLACEMENT3, CIRCLE, PLANE = 1, 20, 40
FIXED_REF_SWEPT_SOLID = 54
EDGE_CURVE, ORIENTED_EDGE, EDGE_LOOP, POLY_LOOP, FACE_BOUND, FACE_SURFACE = 60, 61, 62, 63, 64, 65

T_BAR, W_BAR = 0.04, 0.42  # flat bar section (x along the bend plane's normal, y in the plane)
R_BEND = 0.5


class Ngeom:
    def __init__(self):
        self.recs: list[bytes] = []

    def add(self, tag, payload) -> int:
        self.recs.append(struct.pack("<ii", tag, len(payload)) + payload)
        return len(self.recs) - 1

    def placement3(self, loc=(0, 0, 0), axis=(0, 0, 1), ref=(1, 0, 0)) -> int:
        return self.add(PLACEMENT3, struct.pack("<9d", *loc, *axis, *ref))

    def poly_bound(self, pts2d) -> int:
        loop = self.add(
            POLY_LOOP, struct.pack("<i", len(pts2d)) + b"".join(struct.pack("<3d", x, y, 0.0) for x, y in pts2d)
        )
        return self.add(FACE_BOUND, struct.pack("<ii", loop, 1))

    def circle_bound(self, r) -> int:
        circ = self.add(CIRCLE, struct.pack("<id", self.placement3(), r))
        edge = self.add(EDGE_CURVE, struct.pack("<3d3dii", r, 0, 0, r, 0, 0, circ, 1))
        oedge = self.add(ORIENTED_EDGE, struct.pack("<iiiidd", edge, 1, 0, 1, 0.0, 2 * math.pi))
        loop = self.add(EDGE_LOOP, struct.pack("<ii", 1, oedge))
        return self.add(FACE_BOUND, struct.pack("<ii", loop, 1))

    def profile(self, bounds) -> int:
        plane = self.add(PLANE, struct.pack("<i", self.placement3()))
        return self.add(
            FACE_SURFACE, struct.pack("<iii", plane, 1, len(bounds)) + struct.pack(f"<{len(bounds)}i", *bounds)
        )

    def sweep(self, profile, origin, dx, dy) -> int:
        n = len(origin)
        flat = lambda a: struct.pack(f"<{3 * n}d", *np.asarray(a, float).reshape(-1))
        return self.add(
            FIXED_REF_SWEPT_SOLID,
            struct.pack("<iii", profile, self.placement3(), n) + flat(origin) + flat(dx) + flat(dy),
        )

    def blob(self, root) -> bytes:
        out = b"ADANGEOM" + struct.pack("<ii", 1, len(self.recs)) + b"".join(self.recs)
        return out + struct.pack("<i", 1) + struct.pack("<ii", root, 5) + b"swept"


def bent_path():
    """1 m along x, a 90 degree bend of radius R_BEND in the XZ plane (10 degree chords), 1 m along z."""
    pts = [(0.0, 0.0, 0.0)]
    cx, cz = 1.0, R_BEND
    for k in range(10):
        a = math.radians(-90 + 9 * k)
        pts.append((cx + R_BEND * math.cos(a), 0.0, cz + R_BEND * math.sin(a)))
    pts.append((1.0 + R_BEND, 0.0, R_BEND))
    pts.append((1.0 + R_BEND, 0.0, R_BEND + 1.0))
    return np.asarray(pts)


def tangents(p):
    t = np.empty_like(p)
    t[0], t[-1] = p[1] - p[0], p[-1] - p[-2]
    t[1:-1] = p[2:] - p[:-2]
    return t / np.linalg.norm(t, axis=1)[:, None]


def exact_tangents(p):
    """The path's own tangents (what a beam-sweep producer writes), not chord estimates: along x on
    the straight run, d/da (cos a, 0, sin a) on the arc, along z on the last run."""
    t = np.zeros_like(p)
    t[0] = (1.0, 0.0, 0.0)
    for k in range(10):
        a = math.radians(-90 + 9 * k)
        t[k + 1] = (-math.sin(a), 0.0, math.cos(a))
    t[11:] = (0.0, 0.0, 1.0)
    return t


def rect(w, h):
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]


NORMAL = np.array([0.0, 1.0, 0.0])  # the bend plane's normal


def flat_bar_blob(frame: str, exact: bool = False, hollow: bool = False, scale: float = 1.0) -> bytes:
    p = bent_path()
    t = exact_tangents(p) if exact else tangents(p)
    g = Ngeom()
    if frame == "x-fixed":  # profile x = the plane normal (a fixed reference), y = t x x
        dx = np.tile(NORMAL, (len(p), 1))
        dy = np.cross(t, dx)
        prof = g.profile([g.poly_bound(rect(T_BAR, W_BAR))])
    elif frame == "y-fixed":  # profile x in the plane, y = t x x = -normal: the fixed axis is y
        dx = np.cross(t, NORMAL)
        dy = np.cross(t, dx)
        prof = g.profile([g.poly_bound(rect(W_BAR, T_BAR))])
    else:  # "twisted": the section turns about the path, no fixed reference
        ang = np.linspace(0.0, math.pi / 3, len(p))
        n0 = np.tile(NORMAL, (len(p), 1))
        l0 = np.cross(t, n0)
        dx = np.cos(ang)[:, None] * n0 + np.sin(ang)[:, None] * l0
        dy = np.cross(t, dx)
        bounds = [g.poly_bound(rect(T_BAR * scale, W_BAR * scale))]
        if hollow:  # a rectangular tube: the hole's walls must face into the hole
            bounds.append(g.poly_bound(rect(T_BAR / 2, W_BAR / 2)[::-1]))
        prof = g.profile(bounds)
    return g.blob(g.sweep(prof, p, dx, dy))


def disk_blob(r=0.05) -> bytes:
    p = bent_path()
    t = tangents(p)
    dx = np.tile(NORMAL, (len(p), 1))
    g = Ngeom()
    return g.blob(g.sweep(g.profile([g.circle_bound(r)]), p, dx, np.cross(t, dx)))


def volume(p, t) -> float:
    tri = p[t]
    c = p.mean(axis=0)
    return float(np.einsum("ij,ij->i", tri[:, 0] - c, np.cross(tri[:, 1] - c, tri[:, 2] - c)).sum() / 6.0)


def blob_volume(blob) -> float:
    m = cad.tessellate_stream(blob, deflection=2.0, angular_deg=10.0)
    p = np.asarray(m.positions, dtype=np.float64).reshape(-1, 3)
    return volume(p, np.asarray(m.indices, dtype=np.int64).reshape(-1, 3))


def glb_volume(path) -> float:
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20 : 20 + n])
    binc = b[20 + n + 8 :]
    ct = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}

    def acc(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        arr = np.frombuffer(
            binc, ct[a["componentType"]], a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)
        )
        return arr.reshape(-1, k) if k > 1 else arr

    total = 0.0
    for node in j["nodes"]:
        if "mesh" not in node:
            continue
        for prim in j["meshes"][node["mesh"]]["primitives"]:
            p = acc(prim["attributes"]["POSITION"]).astype(np.float64)
            total += volume(p, acc(prim["indices"]).astype(np.int64).reshape(-1, 3))
    return total


IFC_SHELL = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'test','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCDIRECTION((0.,0.,1.));
#3=IFCDIRECTION((1.,0.,0.));
#4=IFCAXIS2PLACEMENT3D(#1,#2,#3);
#5=IFCDIRECTION((1.,0.));
#6=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#4,#5);
#7=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#8=IFCUNITASSIGNMENT((#7));
#9=IFCPROJECT('0aaaaaaaaaaaaaaaaaaaaa',$,'sweep test',$,$,$,$,(#6),#8);
#10=IFCAXIS2PLACEMENT3D(#1,$,$);
#11=IFCLOCALPLACEMENT($,#10);
"""


def ifc_of(blob, tmp_path):
    spf, nid, body, rep_type = cad.ngeom_to_ifc_body_spf(blob, 100)
    if not body:
        return None, spf
    wrap = (
        f"#{nid}=IFCSHAPEREPRESENTATION(#6,'Body','{rep_type}',(#{body}));\n"
        f"#{nid + 1}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{nid}));\n"
        f"#{nid + 2}=IFCMEMBER('1aaaaaaaaaaaaaaaaaaaaa',$,'bar',$,$,#11,#{nid + 1},$,$);\n"
    )
    out = tmp_path / "sweep.ifc"
    out.write_text(IFC_SHELL + spf + wrap + "ENDSEC;\nEND-ISO-10303-21;\n")
    return out, spf


@pytest.mark.parametrize("frame", ["x-fixed", "y-fixed"])
def test_flat_bar_sweep_round_trips_as_a_fixed_reference_sweep(frame, tmp_path):
    blob = flat_bar_blob(frame)
    ifc, spf = ifc_of(blob, tmp_path)
    assert ifc is not None
    assert "IfcFixedReferenceSweptAreaSolid" in spf
    assert "IfcSweptDiskSolid" not in spf
    exact = T_BAR * W_BAR * float(np.linalg.norm(np.diff(bent_path(), axis=0), axis=1).sum())
    assert blob_volume(blob) == pytest.approx(exact, rel=1e-3)
    glb = tmp_path / "sweep.glb"
    assert cad.stream_ifc_to_glb(str(ifc), str(glb), meshopt=False) == 1
    assert glb_volume(glb) == pytest.approx(exact, rel=1e-3)


def test_disk_sweep_stays_a_swept_disk(tmp_path):
    _ifc, spf = ifc_of(disk_blob(0.05), tmp_path)
    assert "IfcSweptDiskSolid" in spf and "IfcFixedReferenceSweptAreaSolid" not in spf
    assert "0.05" in spf.split("IfcSweptDiskSolid")[1].split(")")[0] + ")"


@pytest.mark.parametrize("frame", ["x-fixed", "y-fixed"])
def test_exact_tangent_planar_sweep_is_a_fixed_reference_sweep(frame, tmp_path):
    """A straight run meeting an arc: the producer's exact tangent there differs from the chord
    estimate by half a chord's turn, which used to fail the 1e-4 frame check and drop the body."""
    blob = flat_bar_blob(frame, exact=True)
    ifc, spf = ifc_of(blob, tmp_path)
    assert ifc is not None, "the planar sweep was dropped"
    assert "IfcFixedReferenceSweptAreaSolid" in spf and "IfcFacetedBrep" not in spf
    # the fixed reference is the bend plane's normal (x-fixed: +normal; y-fixed: t x (t x n) = -n)
    ref = spf.split("IfcFixedReferenceSweptAreaSolid")[1].split(")")[0].split(",")[-1].strip("#")
    line = next(ln for ln in spf.splitlines() if ln.startswith(f"#{ref}="))
    vals = [float(v) for v in line.split("((")[1].split("))")[0].split(",")]
    assert np.allclose(vals, NORMAL if frame == "x-fixed" else -NORMAL, atol=1e-9)
    exact = T_BAR * W_BAR * float(np.linalg.norm(np.diff(bent_path(), axis=0), axis=1).sum())
    glb = tmp_path / "sweep.glb"
    assert cad.stream_ifc_to_glb(str(ifc), str(glb), meshopt=False) == 1
    assert glb_volume(glb) == pytest.approx(exact, rel=1e-3)


@pytest.mark.parametrize("hollow", [False, True])
def test_twisted_sweep_is_kept_as_a_faceted_brep_not_a_disk(hollow, tmp_path):
    blob = flat_bar_blob("twisted", hollow=hollow)
    ifc, spf = ifc_of(blob, tmp_path)
    assert ifc is not None, "a sweep with no fixed reference must not be dropped"
    assert "IfcFacetedBrep" in spf
    assert "IfcSweptDiskSolid" not in spf and "IfcFixedReferenceSweptAreaSolid" not in spf
    assert cad.ngeom_to_ifc_body_spf(blob, 100)[3] == "Brep"
    # the same stations' solid (outer minus the hole's own solid), from the NGEOM tessellator
    expected = blob_volume(flat_bar_blob("twisted"))
    if hollow:
        expected -= blob_volume(flat_bar_blob("twisted", scale=0.5))
    glb = tmp_path / "sweep.glb"
    assert cad.stream_ifc_to_glb(str(ifc), str(glb), meshopt=False) == 1
    assert glb_volume(glb) == pytest.approx(expected, rel=1e-4)
