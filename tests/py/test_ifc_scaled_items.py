"""IFC mapped items with a scale or a mirror, and openings written as mapped items.

A revolved solid or a boolean under a scale was left out of the output, an opening written as a mapped item was not
cut, a mapped item inside another gave two bodies instead of one, and a mirror turned the faces inwards. Every body
is made here from its numbers and measured in GLB, STL, OBJ and STEP: volume (positive only if the faces look
outwards), extents, and the number of closed solids.
"""

import json
import math
import os
import pathlib
import struct
import subprocess
import sys

import numpy as np
import pytest
from ngeom_blob import EXTRUDED_SOLID, Ngeom

cad = pytest.importorskip("adacpp.cad")

FORMATS = ["glb", "stl", "obj", "step"]
in_every_format = pytest.mark.parametrize("fmt", FORMATS)
FACETS = 1.2e-2  # what a mesh of a round body may lack of its volume

HEAD = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCAXIS2PLACEMENT3D(#1,$,$);
#3=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#2,$);
#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#5=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);
#6=IFCUNITASSIGNMENT((#4,#5));
#7=IFCPROJECT('0project00000000000000',$,'p',$,$,$,$,(#3),#6);
#8=IFCLOCALPLACEMENT($,#2);
#9=IFCDIRECTION((0.,0.,1.));
#10=IFCDIRECTION((0.,1.,0.));
"""


class Ifc:
    def __init__(self):
        self.lines, self.n, self.products = [], 100, 0

    def add(self, text):
        self.n += 1
        self.lines.append(f"#{self.n}={text};\n")
        return f"#{self.n}"

    def point(self, *p):
        return self.add("IFCCARTESIANPOINT((" + ",".join(repr(float(v)) for v in p) + "))")

    def outline(self, lo, hi):
        p = [self.point(*q) for q in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]
        line = self.add("IFCPOLYLINE((" + ",".join([*p, p[0]]) + "))")
        return self.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,{line})")

    def box(self, lo, hi):
        at = self.add(f"IFCAXIS2PLACEMENT3D({self.point(0, 0, lo[2])},$,$)")
        return self.add(f"IFCEXTRUDEDAREASOLID({self.outline(lo, hi)},{at},#9,{float(hi[2] - lo[2])!r})")

    def ring(self, inner, outer, height, angle):
        """A rectangle beside the y axis, turned about it."""
        profile = self.outline((inner, 0), (outer, height))
        return self.add(f"IFCREVOLVEDAREASOLID({profile},#2,{self.add('IFCAXIS1PLACEMENT(#1,#10)')},{angle!r})")

    def disk(self, path, radius):
        line = self.add(f"IFCPOLYLINE(({','.join(self.point(*p) for p in path)}))")
        return self.add(f"IFCSWEPTDISKSOLID({line},{radius!r},$,$,$)")

    def brep(self, lo, hi):
        """The same box as a closed shell of six polygons."""
        p = [self.point(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
        faces = []
        for corners in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
            loop = self.add(f"IFCPOLYLOOP(({','.join(p[c] for c in corners)}))")
            faces.append(self.add(f"IFCFACE(({self.add(f'IFCFACEOUTERBOUND({loop},.T.)')}))"))
        shell = self.add(f"IFCCLOSEDSHELL(({','.join(faces)}))")
        return self.add(f"IFCFACETEDBREP({shell})")

    def difference(self, a, b):
        return self.add(f"IFCBOOLEANRESULT(.DIFFERENCE.,{a},{b})")

    def shape(self, *items):
        return self.add(f"IFCSHAPEREPRESENTATION(#3,'Body','',({','.join(items)}))")

    def map(self, *items):
        return self.add(f"IFCREPRESENTATIONMAP(#2,{self.shape(*items)})")

    def mapped(self, source, scale=(1, 1, 1), move=(0, 0, 0), turn=0.0):
        """`source` (a map) scaled along x, y, z (below 0: mirrored), turned about z, moved."""
        c, s = math.cos(turn), math.sin(turn)
        axes = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) * np.sign(scale)[:, None]
        x, y, z = (self.add("IFCDIRECTION((" + ",".join(repr(float(v)) for v in a) + "))") for a in axes)
        k = [repr(float(abs(v))) for v in scale]
        if k[0] == k[1] == k[2]:
            op = f"IFCCARTESIANTRANSFORMATIONOPERATOR3D({x},{y},{self.point(*move)},{k[0]},{z})"
        else:
            op = f"IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM({x},{y},{self.point(*move)},{k[0]},{z},{k[1]},{k[2]})"
        return self.add(f"IFCMAPPEDITEM({source},{self.add(op)})")

    def product(self, *items, at=(0, 0, 0), cls="IFCBUILDINGELEMENTPROXY"):
        self.products += 1
        place = self.add(f"IFCLOCALPLACEMENT($,{self.add(f'IFCAXIS2PLACEMENT3D({self.point(*at)},$,$)')})")
        shape = self.add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({self.shape(*items)}))")
        return self.add(f"{cls}('0p{self.products:020d}',$,'p{self.products}',$,$,{place},{shape},$,$)")

    def opening(self, host, *items, at=(0, 0, 0)):
        hole = self.product(*items, at=at, cls="IFCOPENINGELEMENT")
        self.add(f"IFCRELVOIDSELEMENT('0v{self.n:020d}',$,$,$,{host},{hole})")

    def write(self, path):
        path.write_text(HEAD + "".join(self.lines) + "ENDSEC;\nEND-ISO-10303-21;\n")
        return str(path)


# -- measuring -------------------------------------------------------------------------------------------


def glb_triangles(path):
    b = pathlib.Path(path).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, data = json.loads(b[20 : 20 + n]), b[28 + n :]

    def read(i):
        a = j["accessors"][i]
        kind = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        at = j["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(data, kind, a["count"] * {"SCALAR": 1, "VEC3": 3}[a["type"]], at)

    parts = [p for m in j["meshes"] for p in m["primitives"]]
    return np.concatenate([read(p["attributes"]["POSITION"]).reshape(-1, 3)[read(p["indices"])] for p in parts])


def convert(ifc, tmp_path, fmt):
    """The triangles of `ifc` by way of one format, (n, 3, 3)."""
    out = str(tmp_path / f"out.{fmt}")
    if fmt == "glb":
        cad.stream_ifc_to_glb(ifc, out, deflection=1e-3, angular_deg=6.0, meshopt=False, num_threads=1)
        assert cad.last_stream_ifc_to_glb_report().get("incomplete", []) == []
        tris = glb_triangles(out)
    elif fmt == "step":
        stats = cad.stream_ifc_to_step(ifc, out)
        assert (stats["products_skipped"], stats["drop_reasons"]) == (0, {})
        mesh = cad.stream_step_to_meshes(out, deflection=1e-3, angular_deg=6.0)
        tris = np.array(mesh.positions, float).reshape(-1, 3)[np.array(mesh.indices, int)]
    else:
        stream = cad.IfcNgeomStream(ifc)
        records = [(meta.id, bytes(blob), None, meta.transforms) for blob, meta in stream]
        assert stream.products_skipped == 0
        return convert_records(records, tmp_path, fmt)
    return np.asarray(tris, float).reshape(-1, 3, 3)


def convert_records(records, tmp_path, fmt):
    """The triangles of (name, blob, colour, placements) records in a GLB, STL or OBJ."""
    out = str(tmp_path / f"out.{fmt}")
    if fmt == "glb":
        cad.stream_ngeom_to_glb(records, out, deflection=1e-3, angular_deg=6.0, meshopt=False)
        tris = glb_triangles(out)
    else:
        cad.stream_ngeom_to_mesh(records, out, fmt, deflection=1e-3, angular_deg=6.0)
        if fmt == "stl":
            raw = np.frombuffer(pathlib.Path(out).read_bytes()[84:], np.uint8).reshape(-1, 50)
            tris = np.frombuffer(raw[:, 12:48].tobytes(), np.float32)
        else:
            rows = [ln.split() for ln in pathlib.Path(out).read_text().splitlines()]
            points = np.array([r[1:4] for r in rows if r and r[0] == "v"], float)
            tris = points[np.array([[c.split("/")[0] for c in r[1:4]] for r in rows if r and r[0] == "f"], int) - 1]
    return np.asarray(tris, float).reshape(-1, 3, 3)


def volume(tris):
    return float(np.sum(tris[:, 0] * np.cross(tris[:, 1], tris[:, 2]))) / 6.0


def closed_solids(tris):
    """How many separate closed surfaces the triangles make; every edge must be passed once each way."""
    size = np.ptp(tris.reshape(-1, 3), axis=0).max()
    _, ids = np.unique(np.round(tris.reshape(-1, 3) / (1e-5 * size)), axis=0, return_inverse=True)
    corners = ids.reshape(-1, 3)
    corners = corners[[len(set(c)) == 3 for c in corners.tolist()]]
    edges, parent = {}, list(range(ids.max() + 1))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b, c in corners.tolist():
        for e in ((a, b), (b, c), (c, a)):
            edges[e] = edges.get(e, 0) + 1
            parent[root(e[0])] = root(e[1])
    assert all(edges.get((b, a), 0) == n for (a, b), n in edges.items()), "open"
    return len({root(int(i)) for i in corners[:, 0]})


def check(tmp_path, m, fmt, expected, solids=1, lo=None, hi=None, rel=1e-5):
    tris = convert(m.write(tmp_path / "m.ifc"), tmp_path, fmt)
    assert volume(tris) == pytest.approx(expected, rel=rel)
    if fmt != "step" or rel < 1e-4:  # the pieces of a round B-rep are meshed face by face
        assert closed_solids(tris) == solids
    points = tris.reshape(-1, 3)
    if lo is not None:
        assert points.min(axis=0) == pytest.approx(lo, abs=1e-2) and points.max(axis=0) == pytest.approx(hi, abs=1e-2)
    return tris


# -- the bodies ------------------------------------------------------------------------------------------

BOX = ((0, 0, 0), (1, 2, 2))  # 4
HOLE = ((0.25, 0.5, -1), (0.75, 1.5, 3))  # takes 1 out of BOX
SCALES = {"equal": (2, 2, 2), "unequal": (2, 3, 0.5), "mirror": (-1, 1, 1), "mirror and scales": (2, 3, -0.5)}
scaled = pytest.mark.parametrize("scale", SCALES.values(), ids=SCALES)
RINGS = {
    "part of a turn": (1, 2, 1, 1.0),
    "whole turn": (1, 2, 1, 2 * math.pi),
    "whole turn at the axis": (0, 1, 2, 2 * math.pi),
    "part of a turn at the axis": (0, 1, 2, 2.0),
}
rings = pytest.mark.parametrize("ring", RINGS.values(), ids=RINGS)


def ring_volume(inner, outer, height, angle):
    return 0.5 * angle * (outer**2 - inner**2) * height


def det(scale):
    return abs(math.prod(scale))


@in_every_format
@scaled
def test_extrusion(scale, fmt, tmp_path):
    m = Ifc()
    m.product(m.mapped(m.map(m.box(*BOX)), scale, (5, 0, 0)), at=(0, 0, 1))
    ends = np.sort(np.array([[0, 0, 0], np.multiply(BOX[1], scale)]), axis=0) + (5, 0, 1)
    check(tmp_path, m, fmt, 4 * det(scale), lo=ends[0], hi=ends[1])


@in_every_format
@scaled
@rings
def test_revolved_solid(ring, scale, fmt, tmp_path):
    m = Ifc()
    m.product(m.mapped(m.map(m.ring(*ring)), scale, (1, 2, 3), turn=0.4))
    check(tmp_path, m, fmt, ring_volume(*ring) * det(scale), rel=FACETS)


@in_every_format
@scaled
def test_swept_disk(scale, fmt, tmp_path):
    m = Ifc()
    m.product(m.mapped(m.map(m.disk([(0, 0, 0), (0, 0, 2), (0, 3, 2)], 0.25)), scale))
    m2 = Ifc()
    m2.product(m2.disk([(0, 0, 0), (0, 0, 2), (0, 3, 2)], 0.25))
    plain = volume(convert(m2.write(tmp_path / "plain.ifc"), tmp_path, "glb"))
    check(tmp_path, m, fmt, plain * det(scale), rel=1e-4)


@in_every_format
@scaled
def test_boolean(scale, fmt, tmp_path):
    m = Ifc()
    m.product(m.mapped(m.map(m.difference(m.box(*BOX), m.box(*HOLE))), scale))
    check(tmp_path, m, fmt, 3 * det(scale))


@in_every_format
@pytest.mark.parametrize("scale", [(2, 2, 2), (2, 3, 0.5)], ids=["equal", "unequal"])
def test_boolean_with_a_revolved_operand(scale, fmt, tmp_path):
    m = Ifc()
    drum = m.ring(0, 0.5, 2, 2 * math.pi)
    m.product(m.mapped(m.map(m.difference(m.box((-1, 0, -1), (1, 1, 1)), drum)), scale))
    check(tmp_path, m, fmt, (4 - math.pi / 4) * det(scale), rel=FACETS)


def test_a_revolved_solid_stays_one_under_an_equal_scale(tmp_path):
    for scale, native in (((2, 2, 2), True), ((-2, 2, 2), True), ((2, 3, 0.5), False)):
        m = Ifc()
        m.product(m.mapped(m.map(m.ring(1, 2, 1, 1.0)), scale))
        out = tmp_path / "out.stp"
        cad.stream_ifc_to_step(m.write(tmp_path / "m.ifc"), str(out))
        text = out.read_text()
        assert ("REVOLVED_AREA_SOLID(" in text, "MANIFOLD_SOLID_BREP(" in text) == (native, not native)


# -- openings --------------------------------------------------------------------------------------------


@in_every_format
@scaled
def test_opening_scaled_like_its_host(scale, fmt, tmp_path):
    m = Ifc()
    host = m.product(m.mapped(m.map(m.box(*BOX)), scale), at=(1, 2, 3))
    m.opening(host, m.mapped(m.map(m.box(*HOLE)), scale), at=(1, 2, 3))
    ends = np.sort(np.array([[0, 0, 0], np.multiply(BOX[1], scale)]), axis=0) + (1, 2, 3)
    check(tmp_path, m, fmt, 3 * det(scale), lo=ends[0], hi=ends[1])


@in_every_format
def test_mapped_opening_in_a_plain_host(fmt, tmp_path):
    m = Ifc()
    host = m.product(m.box(*BOX))
    m.opening(host, m.mapped(m.map(m.box(*HOLE))))
    check(tmp_path, m, fmt, 3)


@in_every_format
def test_plain_opening_in_a_scaled_host(fmt, tmp_path):
    m = Ifc()
    host = m.product(m.mapped(m.map(m.box(*BOX)), (2, 3, 0.5), (4, 0, 0), turn=0.5))
    c, s = math.cos(0.5), math.sin(0.5)
    m.opening(host, m.box((-0.25, -0.25, -1), (0.25, 0.25, 3)), at=(4 + c - 3 * s, s + 3 * c, 0))
    check(tmp_path, m, fmt, 12 - 0.25)


@in_every_format
@scaled
@pytest.mark.parametrize("angle", [2 * math.pi, 2.0], ids=["whole turn", "part of a turn"])
def test_revolved_opening(angle, scale, fmt, tmp_path):
    """A drum about y, taken out of a box twice as wide as the drum is."""
    m = Ifc()
    size = np.abs(scale)
    host = m.product(m.box(tuple(-2 * size * (1, 0, 1)), tuple(2 * size)))
    m.opening(host, m.mapped(m.map(m.ring(0, 1, 1, angle)), scale))
    check(tmp_path, m, fmt, (32 - angle / 2) * det(scale), rel=2e-3)


@in_every_format
def test_mapped_opening_of_two_solids(fmt, tmp_path):
    m = Ifc()
    host = m.product(m.box(*BOX))
    both = m.map(m.box((0.25, 0.25, -1), (0.75, 0.75, 3)), m.box((0.25, 1, -1), (0.75, 1.5, 3)))
    m.opening(host, m.mapped(both))
    check(tmp_path, m, fmt, 4 - 2 * 0.5)


@in_every_format
def test_opening_in_one_of_two_copies(fmt, tmp_path):
    """One product, its box placed twice, the second time at scale 2. The hole is in the second only."""
    m = Ifc()
    source = m.map(m.box(*BOX))
    host = m.product(m.mapped(source), m.mapped(source, (2, 2, 2), (10, 0, 0)))
    m.opening(host, m.mapped(m.map(m.box(*HOLE)), (2, 2, 2), (10, 0, 0)))
    tris = check(tmp_path, m, fmt, 4 + 24, solids=2, lo=(0, 0, 0), hi=(12, 4, 4))
    assert volume(tris[tris[:, :, 0].max(axis=1) < 5]) == pytest.approx(4, rel=1e-5)


@in_every_format
def test_two_products_of_one_map_each_with_the_opening(fmt, tmp_path):
    m = Ifc()
    source, hole = m.map(m.box(*BOX)), m.map(m.box(*HOLE))
    for x, k in ((0, 1), (10, 2)):
        m.opening(m.product(m.mapped(source, (k, k, k)), at=(x, 0, 0)), m.mapped(hole, (k, k, k)), at=(x, 0, 0))
    check(tmp_path, m, fmt, 3 + 24, solids=2)


# -- a mapped item inside a mapped item ------------------------------------------------------------------


def nested(m, item):
    """Scaled by 2, 3, 0.5 and moved, then by 2 and moved: 24 times the volume."""
    return m.mapped(m.map(m.mapped(m.map(item), (2, 3, 0.5), (1, 0, 0))), (2, 2, 2), (0, 5, 0))


@in_every_format
@pytest.mark.parametrize("kind", ["extrusion", "boolean"])
def test_mapped_item_in_a_mapped_item(kind, fmt, tmp_path):
    m = Ifc()
    item = m.box(*BOX)
    m.product(nested(m, m.difference(item, m.box(*HOLE)) if kind == "boolean" else item))
    check(tmp_path, m, fmt, 24 * (3 if kind == "boolean" else 4), lo=(2, 5, 0), hi=(6, 17, 2))


@in_every_format
def test_nested_mapped_opening(fmt, tmp_path):
    m = Ifc()
    m.opening(m.product(nested(m, m.box(*BOX))), nested(m, m.box(*HOLE)))
    check(tmp_path, m, fmt, 24 * 3, lo=(2, 5, 0), hi=(6, 17, 2))


def no_body(m, kind):
    """An item that places, bounds or outlines something, far from any body."""
    at = m.point(50, 50, 50)
    if kind == "bounding box":
        return m.add(f"IFCBOUNDINGBOX({at},1.,1.,1.)")
    return at if kind == "point" else m.add(f"IFCPOLYLINE(({at},{m.point(60, 50, 50)}))")


@in_every_format
@pytest.mark.parametrize("kind", ["point", "bounding box"])
@pytest.mark.parametrize("where", ["beside", "mapped beside", "mapped in the product"])
def test_an_annotation_is_no_body(where, kind, fmt, tmp_path):
    m = Ifc()
    note, box = no_body(m, kind), m.box(*BOX)
    if where == "beside":
        m.product(m.mapped(m.map(note, m.mapped(m.map(box), (2, 2, 2))), move=(3, 0, 0)))
    elif where == "mapped beside":
        m.product(m.mapped(m.map(m.mapped(m.map(note)), m.mapped(m.map(box), (2, 2, 2))), move=(3, 0, 0)))
    else:
        m.product(m.mapped(m.map(box), (2, 2, 2), (3, 0, 0)), m.mapped(m.map(note), move=(9, 9, 9)))
    check(tmp_path, m, fmt, 32, lo=(3, 0, 0), hi=(5, 4, 4))


def test_a_curve_beside_a_mapped_item_is_only_a_curve(tmp_path, capfd):
    m = Ifc()
    m.product(m.mapped(m.map(no_body(m, "curve"), m.mapped(m.map(m.box(*BOX))))))
    _, err = lost(tmp_path, capfd, m)
    assert "a curve beside the solid" in err and "a body beside" not in err
    assert left_of(tmp_path) == pytest.approx(4)


@in_every_format
@pytest.mark.parametrize("kind", ["point", "bounding box", "curve"])
def test_what_is_no_body_in_a_mapped_opening_cuts_nothing(kind, fmt, tmp_path):
    m = Ifc()
    m.opening(m.product(m.box(*BOX)), m.mapped(m.map(no_body(m, kind), m.box(*HOLE))))
    check(tmp_path, m, fmt, 3)


# -- bodies made of faces: one list of them and one of placements ----------------------------------------

UNIT = ((0, 0, 0), (1, 1, 1))
AT_2 = ((2, 0, 0), (3, 1, 1))


def check_cubes(tmp_path, m, fmt, n, size=1):
    """`n` cubes and nothing twice. All stand on z = 0: a mesh of polygons may have its lowest face the wrong way round,
    which there adds nothing to the volume."""
    tris = convert(m.write(tmp_path / "m.ifc"), tmp_path, fmt)
    assert len(tris) == 12 * n and volume(tris) == pytest.approx(n * size**3, rel=1e-5)
    return tris.reshape(-1, 3)


@in_every_format
@pytest.mark.parametrize("case", ["twice", "twice in a map", "map of a map, twice", "plain and mapped"])
def test_one_body_of_faces_placed_twice(case, fmt, tmp_path):
    m = Ifc()
    body = m.brep(*UNIT)
    source, k = m.map(body), 1
    move = {"move": (5, 0, 0)}
    if case == "twice":
        m.product(m.mapped(source), m.mapped(source, **move))
    elif case == "twice in a map":
        m.product(m.mapped(m.map(m.mapped(source), m.mapped(source, **move)), (2, 2, 2)))
        k = 2
    elif case == "map of a map, twice":
        outer = m.map(m.mapped(source))
        m.product(m.mapped(outer), m.mapped(outer, **move))
    else:
        m.product(body, m.mapped(source, **move))
    points = check_cubes(tmp_path, m, fmt, 2, k)
    assert points.min(axis=0) == pytest.approx((0, 0, 0)) and points.max(axis=0) == pytest.approx((6 * k, k, k))


@in_every_format
@pytest.mark.parametrize("case", ["as they are", "plain and mapped", "moved", "both twice", "one map"])
def test_two_bodies_of_faces_placed_alike(case, fmt, tmp_path):
    m = Ifc()
    a, b = m.brep(*UNIT), m.brep(*AT_2)
    if case == "one map":
        m.product(m.mapped(m.map(a, b), move=(0, 4, 0)))
    elif case == "plain and mapped":
        m.product(a, m.mapped(m.map(b)))
    else:
        moves = {"as they are": [(0, 0, 0)], "moved": [(0, 4, 0)], "both twice": [(0, 0, 0), (0, 4, 0)]}[case]
        sources = [m.map(a), m.map(b)]
        m.product(*(m.mapped(s, move=v) for s in sources for v in moves))
    points = check_cubes(tmp_path, m, fmt, 4 if case == "both twice" else 2)
    top = 1 if case in ("as they are", "plain and mapped") else 5
    assert points.max(axis=0) == pytest.approx((3, top, 1))


@pytest.mark.parametrize("case", ["both mapped", "one plain", "in one map"])
def test_two_bodies_of_faces_placed_differently_are_counted(case, tmp_path, capfd):
    m = Ifc()
    a, b = m.brep(*UNIT), m.mapped(m.map(m.brep(*AT_2)), move=(0, 4, 0))
    if case == "both mapped":
        m.product(m.mapped(m.map(a)), b)
    elif case == "one plain":
        m.product(a, b)
    else:
        m.product(m.mapped(m.map(a, b)))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["dropped"]) == 1 and "bodies of faces that are not all placed alike" in err


def test_an_opening_in_a_body_of_faces_placed_twice_is_counted(tmp_path, capfd):
    m = Ifc()
    source = m.map(m.brep(*UNIT))
    m.opening(m.product(m.mapped(source), m.mapped(source, move=(5, 0, 0))), m.box((0.25, 0.25, -1), (0.75, 0.75, 2)))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["incomplete"]) == 1 and "the openings of a body of faces placed several times" in err
    assert left_of(tmp_path) == pytest.approx(2)


def test_a_body_of_faces_placed_often_has_its_faces_once(tmp_path):
    m = Ifc()
    source = m.map(m.brep(*UNIT))
    m.product(*(m.mapped(source, move=(2 * k, 0, 0)) for k in range(100)))
    (blob, meta), *more = cad.IfcNgeomStream(m.write(tmp_path / "m.ifc"))
    assert not more and len(meta.transforms) == 100
    single = Ifc()
    single.product(single.brep(*UNIT))
    ((one, _),) = cad.IfcNgeomStream(single.write(tmp_path / "one.ifc"))
    assert len(bytes(blob)) == len(bytes(one))


# -- one solid, used directly and through a mapped item --------------------------------------------------

SOLIDS = {
    "extrusion": lambda m: m.box(*BOX),
    "revolve": lambda m: m.ring(1, 2, 1, 1.0),
    "sweep": lambda m: m.disk([(0, 0, 0), (0, 0, 2)], 0.25),
    "boolean": lambda m: m.difference(m.box(*BOX), m.box(*HOLE)),
}


@in_every_format
@pytest.mark.parametrize("order", ["direct first", "mapped first", "in one map"])
@pytest.mark.parametrize("kind", SOLIDS)
def test_a_solid_used_directly_and_mapped_is_there_twice(kind, order, fmt, tmp_path):
    single = Ifc()
    single.product(SOLIDS[kind](single))
    one = convert(single.write(tmp_path / "one.ifc"), tmp_path, fmt)
    m = Ifc()
    solid = SOLIDS[kind](m)
    items = [solid, m.mapped(m.map(solid), move=(3, 0, 0))]
    if order == "in one map":
        items = [m.mapped(m.map(*items))]
    m.product(*(items[::-1] if order == "mapped first" else items))
    both = convert(m.write(tmp_path / "m.ifc"), tmp_path, fmt)
    assert len(both) == 2 * len(one) and volume(both) == pytest.approx(2 * volume(one), rel=1e-5)
    points, alone = both.reshape(-1, 3), one.reshape(-1, 3)
    assert points.min(axis=0) == pytest.approx(alone.min(axis=0), abs=1e-5)
    assert points.max(axis=0) == pytest.approx(alone.max(axis=0) + (3, 0, 0), abs=1e-5)


@in_every_format
@pytest.mark.parametrize("x", [0, 3], ids=["direct", "mapped"])
def test_an_opening_in_one_of_the_direct_and_the_mapped_solid(x, fmt, tmp_path):
    m = Ifc()
    box = m.box(*BOX)
    m.opening(m.product(box, m.mapped(m.map(box), move=(3, 0, 0))), m.box(*HOLE), at=(x, 0, 0))
    tris = check(tmp_path, m, fmt, 4 + 3, solids=2, lo=(0, 0, 0), hi=(4, 2, 2))
    assert volume(tris[tris[:, :, 0].max(axis=1) < 2]) == pytest.approx(3 if x == 0 else 4, rel=1e-5)


def test_a_solid_and_another_one_mapped_are_counted(tmp_path, capfd):
    """A swept solid is what stays of such a product in a GLB: only where it is mapped, not where the other is."""
    m = Ifc()
    m.product(m.box(*BOX), m.mapped(m.map(SOLIDS["sweep"](m)), move=(3, 0, 0)))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["incomplete"]) == 1 and "several solids" in err
    assert glb_triangles(tmp_path / "o.glb").reshape(-1, 3)[:, 0].min() == pytest.approx(2.75, abs=1e-2)


# -- a mirror turns the faces round once -----------------------------------------------------------------


def volumes_along_x(tris, n):
    """The signed volume of each of `n` bodies, body k between x = 10 k - 5 and 10 k + 5."""
    k = np.round(tris[:, :, 0].mean(axis=1) / 10)
    return [round(volume(tris[k == i]), 4) for i in range(n)]


def angle_blob():
    """A prism of unequal legs: 1.5 in area, 2 long."""
    b = Ngeom()
    legs = [(0, 0), (2, 0), (2, 0.5), (0.5, 0.5), (0.5, 1.5), (0, 1.5)]
    return b.blob(
        b.add(EXTRUDED_SOLID, struct.pack("<ii4d", b.profile([b.poly_bound(legs)]), b.placement3(), 0, 0, 1, 2))
    )


def matrices():
    """At x = 0, 10, 20, 30: as it is, mirrored, mirrored twice (a half turn), mirrored at scale 2."""
    out = []
    for k, scale in enumerate([(1, 1, 1), (-1, 1, 1), (-1, -1, 1), (2, 2, -2)]):
        m = np.diag([*scale, 1.0])
        m[0, 3] = 10 * k
        out.append([float(v) for v in m.T.reshape(-1)])
    return out


@in_every_format
def test_one_map_used_as_it_is_and_mirrored(fmt, tmp_path):
    """Four products of one map: as it is, mirrored, mirrored inside a mirror, mirrored at scale 2."""
    m = Ifc()
    source = m.map(m.difference(m.box(*BOX), m.box(*HOLE)))
    mirror = m.map(m.mapped(source, (-1, 1, 1)))
    uses = [(source, (1, 1, 1)), (source, (1, -1, 1)), (mirror, (1, -1, 1)), (source, (2, 2, -2))]
    for k, (what, scale) in enumerate(uses):
        m.product(m.mapped(what, scale), at=(10 * k, 0, 0))
    tris = check(tmp_path, m, fmt, 3 + 3 + 3 + 24, solids=4)
    assert volumes_along_x(tris, 4) == pytest.approx([3, 3, 3, 24], rel=1e-4)


@in_every_format
def test_one_product_of_a_plain_and_a_mirrored_copy(fmt, tmp_path):
    m = Ifc()
    source = m.map(m.box(*BOX))
    m.product(m.mapped(source), m.mapped(source, (-1, 1, 1), (10, 0, 0)))
    assert volumes_along_x(check(tmp_path, m, fmt, 8, solids=2), 2) == pytest.approx([4, 4], rel=1e-4)


@pytest.mark.parametrize("fmt", ["glb", "stl", "obj"])
def test_a_record_placed_as_it_is_and_mirrored(fmt, tmp_path):
    """The placements are the record's own: no mapped item, one mesh for all of them."""
    tris = convert_records([("angle", angle_blob(), None, matrices())], tmp_path, fmt)
    assert volumes_along_x(tris, 4) == pytest.approx([3, 3, 3, 24], rel=1e-4)
    assert closed_solids(tris) == 4


@in_every_format
def test_products_mirrored_by_their_own_placement(fmt, tmp_path):
    """Written to IFC from a product's matrix, and read back."""
    ifc = str(tmp_path / "m.ifc")
    records = []
    for k, m in enumerate(matrices()):
        about = {"ifc_class": "IfcBuildingElementProxy", "guid": f"0q{k:020d}", "name": f"p{k}", "placement": m}
        records.append((about["name"], angle_blob(), None, None, None, about))
    model = {"project": {"guid": "0project00000000000000", "name": "p"}, "spatial": []}
    assert cad.stream_ngeom_to_ifc(records, ifc, schema="IFC4", model=model)["skipped"] == []
    tris = convert(ifc, tmp_path, fmt)
    assert volumes_along_x(tris, 4) == pytest.approx([3, 3, 3, 24], rel=1e-4)
    assert closed_solids(tris) == 4


# -- what can't be read is said --------------------------------------------------------------------------


def lost(tmp_path, capfd, m):
    ifc = m.write(tmp_path / "m.ifc")
    cad.stream_ifc_to_glb(ifc, str(tmp_path / "o.glb"), meshopt=False, num_threads=1)
    rep = cad.last_stream_ifc_to_glb_report()
    capfd.readouterr()
    assert cad.stream_ifc_to_step(ifc, str(tmp_path / "o.stp"))["products_skipped"] == 1
    err = capfd.readouterr().err
    assert "[IFC-DROPPED]" in err
    return rep, err


def test_a_flattened_body_is_counted(tmp_path, capfd):
    m = Ifc()
    m.product(m.mapped(m.map(m.box(*BOX)), (1, 1, 1e-15)))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["dropped"]) == 1 and "a body flattened by its placement" in err


def left_of(tmp_path):
    return volume(np.asarray(glb_triangles(tmp_path / "o.glb"), float).reshape(-1, 3, 3))


def test_a_flattened_copy_leaves_the_opening_in_the_others(tmp_path, capfd):
    m = Ifc()
    source = m.map(m.box(*BOX))
    m.opening(m.product(m.mapped(source), m.mapped(source, (1, 1, 1e-15), (9, 0, 0))), m.box(*HOLE))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["incomplete"]) == 1 and "a body flattened by its placement" in err
    assert "the openings of" not in err and left_of(tmp_path) == pytest.approx(3, rel=1e-5)


def test_a_flattened_body_of_faces_leaves_the_other(tmp_path, capfd):
    m = Ifc()
    flat, good = m.map(m.brep(*UNIT)), m.map(m.brep(*BOX))
    m.product(m.mapped(flat, (1, 1, 1e-15)), m.mapped(good, move=(5, 0, 0)))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["incomplete"]) == 1 and "a body flattened by its placement" in err and "alike" not in err
    assert left_of(tmp_path) == pytest.approx(4, rel=1e-5)


def test_nearly_parallel_axes_at_a_large_scale_are_counted(tmp_path, capfd):
    m = Ifc()
    x, y = m.add("IFCDIRECTION((1.,0.,0.))"), m.add("IFCDIRECTION((1.,1.E-10,0.))")
    op = m.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR3D({x},{y},#1,1.E6,$)")
    m.product(m.add(f"IFCMAPPEDITEM({m.map(m.box(*BOX))},{op})"))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["dropped"]) == 1 and "a body flattened by its placement" in err


@in_every_format
def test_a_small_scale_does_not_flatten(fmt, tmp_path):
    m = Ifc()
    m.product(m.mapped(m.map(m.box(*BOX)), (1e-3, 1e-3, 1e-3)))
    check(tmp_path, m, fmt, 4e-9)


def test_a_flattened_opening_is_counted(tmp_path, capfd):
    m = Ifc()
    m.opening(m.product(m.box(*BOX)), m.mapped(m.map(m.box(*HOLE)), (1, 1, 1e-15)))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["incomplete"]) == 1 and "an opening flattened by its placement" in err


def test_a_mapped_opening_that_is_not_cut_is_counted(tmp_path, capfd):
    m = Ifc()
    p = [m.point(*q) for q in ((0, 0, 0), (1, 0, 0), (0, 1, 0))]
    loop = m.add("IFCPOLYLOOP((" + ",".join(p) + "))")
    bound = m.add(f"IFCFACEOUTERBOUND({loop},.T.)")
    face = m.add(f"IFCFACE(({bound}))")
    m.opening(m.product(m.box(*BOX)), m.mapped(m.map(m.add(f"IFCOPENSHELL(({face}))"))))
    rep, err = lost(tmp_path, capfd, m)
    assert len(rep["incomplete"]) == 1 and "an opening made of faces" in err


def limited(ifc, tmp_path):
    """What GLB and STEP say on stderr about `ifc`, and how many products each reports.

    In a process with a time limit and, on Linux, a memory limit: items that double at every level end with neither.
    """
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    run = subprocess.run(
        [sys.executable, "-c", LIMITED, ifc, str(tmp_path / "o")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    return run.stderr, json.loads(run.stdout.splitlines()[-1])


LIMITED = """
import json
import sys

if sys.platform == "linux":  # macOS refuses the limit, Windows has no resource module
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
from adacpp import cad

cad.stream_ifc_to_glb(sys.argv[1], sys.argv[2] + ".glb", meshopt=False, num_threads=1)
report = cad.last_stream_ifc_to_glb_report()
print()
print(json.dumps([len(report["dropped"] + report.get("incomplete", [])), cad.stream_ifc_to_step(sys.argv[1], sys.argv[2] + ".stp")["products_skipped"]]))
"""


@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("opening", [False, True], ids=["body", "opening"])
def test_a_mapped_item_that_contains_itself_is_counted(tmp_path, opening, times):
    m = Ifc()
    shape = m.shape(*["#9003"] * times)
    m.lines += [f"#9001=IFCREPRESENTATIONMAP(#2,{shape});\n", "#9003=IFCMAPPEDITEM(#9001,#9004);\n"]
    m.lines += ["#9004=IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#1,$,$);\n"]
    if opening:
        m.opening(m.product(m.box(*BOX)), "#9003")
    else:
        m.product("#9003")
    err, counts = limited(m.write(tmp_path / "m.ifc"), tmp_path)
    assert counts == [1, 1] and "a mapped item that contains itself" in err


@pytest.mark.parametrize("opening", [False, True], ids=["body", "opening"])
def test_mapped_items_that_double_at_every_level_are_counted(tmp_path, opening):
    m = Ifc()
    items = [m.box(*BOX)]
    for _ in range(30):
        source = m.map(*items)
        items = [m.mapped(source), m.mapped(source, move=(9, 0, 0))]
    if opening:
        m.opening(m.product(m.box(*BOX)), items[0])
    else:
        m.product(*items)
    err, counts = limited(m.write(tmp_path / "m.ifc"), tmp_path)
    assert counts == [1, 1] and "too many mapped items inside others" in err


def test_an_opening_with_very_many_mapped_solids_is_cut(tmp_path):
    m = Ifc()
    item = m.box((0, 0, -1), (0.5, 0.5, 9))
    for _ in range(14):  # 16384 times the same box
        source = m.map(item)
        item = m.mapped(m.map(m.mapped(source), m.mapped(source)))
    m.opening(m.product(m.box((0, 0, 0), (2, 1, 1))), item)
    err, counts = limited(m.write(tmp_path / "m.ifc"), tmp_path)
    assert counts == [0, 0], err
    tris = np.asarray(glb_triangles(tmp_path / "o.glb"), float).reshape(-1, 3, 3)
    assert volume(tris) == pytest.approx(1.75, rel=1e-5)


@in_every_format
def test_one_source_twice_side_by_side_in_a_map_keeps_both(tmp_path, fmt):
    m = Ifc()
    source = m.map(m.box((0, 0, 0), (1, 1, 1)))
    both = m.map(m.mapped(source), m.mapped(source, move=(3, 0, 0)))
    m.product(m.mapped(both, (2, 2, 2)))
    tris = convert(m.write(tmp_path / "m.ifc"), tmp_path, fmt)
    assert volume(tris) == pytest.approx(16, rel=1e-5) and closed_solids(tris) == 2


@in_every_format
def test_one_source_twice_side_by_side_in_an_opening_cuts_both(tmp_path, fmt):
    m = Ifc()
    source = m.map(m.box((1, 1, -1), (2, 2, 9)))
    both = m.map(m.mapped(source), m.mapped(source, move=(3, 0, 0)))
    m.opening(m.product(m.box((0, 0, 0), (6, 3, 1))), m.mapped(both))
    tris = convert(m.write(tmp_path / "m.ifc"), tmp_path, fmt)
    assert volume(tris) == pytest.approx(16, rel=1e-5)
