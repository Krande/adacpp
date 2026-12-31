"""Extrusions, revolved solids and spheres in a STEP file, in every form that files have, read and written again.

The schema's own forms, EXTRUDED_AREA_SOLID and REVOLVED_AREA_SOLID over a bounded surface and EXTRUDED_FACE_SOLID and
REVOLVED_FACE_SOLID over a face, were not read, and a SPHERE wasn't either. Only the form with a position was, that IFC
has and no STEP schema, and it was copied as it is, in which OCC finds no solid.

Volumes and boxes are worked out from the sizes. OCC measures what is written, and the native reader meshes it.
"""

import math
import re

import numpy as np
import pytest
from test_step_cavities import refs
from test_step_to_step_structure import MOVED, TURNED, Model, by_stream

from adacpp import cad

W, H, DEPTH = 2.0, 1.0, 3.0  # the area is a rectangle from (0, 0) to (W, H) in its plane
HOLE = [(0.5, 0.25), (1.5, 0.25), (1.5, 0.75), (0.5, 0.75)]
OUTLINE = [(0, 0), (W, 0), (W, H), (0, H)]
R = 0.25  # of a round hole at the middle
PLACES = {
    "at the origin": ((0, 0, 0), (0, 0, 1), (1, 0, 0)),
    "moved": ((10, 20, 30), (0, 0, 1), (1, 0, 0)),
    "turned": ((10, 20, 30), (0.6, 0, 0.8), (0, 1, 0)),
}


class Areas(Model):
    """`k`: millimetres in a length unit of the file, by the place of the area's plane."""

    def __init__(self, place=PLACES["at the origin"], k=1.0):
        super().__init__()
        self.k = k
        at, z, x = (np.array(v, float) for v in place)
        self.frame = np.column_stack([x, np.cross(z, x), z, at])
        self.flat = self.axis(k * at, z, x)
        self.plane = self.add(f"PLANE('',#{self.flat})")

    def world(self, p, vector=False):
        p = np.array([*p, 0.0][:3])
        return self.frame[:, :3] @ p + (0 if vector else self.frame[:, 3])

    def at(self, p):
        return self.triple("CARTESIAN_POINT", self.k * self.world(p))

    def way(self, v):
        return self.triple("DIRECTION", self.world(v, vector=True))

    def polyline(self, points):
        p = [self.at(q) for q in points]
        return self.add(f"POLYLINE('',{refs([*p, p[0]])})")

    def circle(self, centre=(W / 2, H / 2), r=R):
        c = self.add(f"AXIS2_PLACEMENT_3D('',#{self.at(centre)},#{self.way((0, 0, 1))},#{self.way((1, 0, 0))})")
        return self.add(f"CIRCLE('',#{c},{self.k * r})")

    def boundary(self, *curves, outer=False, written="complex"):
        parts = [self.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#{c})") for c in curves]
        if written == "simple":
            return self.add(f"{'OUTER_' * outer}BOUNDARY_CURVE('',{refs(parts)},.F.)")
        kind = "OUTER_BOUNDARY_CURVE()" if outer else ""
        return self.add(
            f"(BOUNDARY_CURVE()BOUNDED_CURVE()COMPOSITE_CURVE({refs(parts)},.F.)COMPOSITE_CURVE_ON_SURFACE()CURVE()"
            f"GEOMETRIC_REPRESENTATION_ITEM(){kind}REPRESENTATION_ITEM(''))"
        )

    def bounded(self, *boundaries):
        return self.add(f"CURVE_BOUNDED_SURFACE('',#{self.plane},{refs(boundaries)},.F.)")

    def flat_face(self, *outlines, surface=None):
        """Each outline is a list of corners, or None for the round hole."""
        bounds = []
        for i, points in enumerate(outlines):
            if points is None:
                p = self.k * self.world((W / 2 + R, H / 2))
                edges = [self.edge(tuple(p), tuple(p), self.circle())]
            else:
                corners = [tuple(self.k * self.world(p)) for p in points]
                edges = [self.edge(a, b) for a, b in zip(corners, corners[1:] + corners[:1])]
            edges = [self.add(f"ORIENTED_EDGE('',*,*,#{e},.{'FT'[way]}.)") for e, way in edges]
            loop = self.add(f"EDGE_LOOP('',{refs(edges)})")
            bounds.append(self.add(f"FACE_{'OUTER_' * (i == 0)}BOUND('',#{loop},.T.)"))
        return self.add(f"FACE_SURFACE('',{refs(bounds)},#{surface or self.plane},.T.)")

    def area(self, form, hole=None):
        """`hole`: None, "square" or "round"."""
        if form == "face":
            return self.flat_face(OUTLINE, *{None: [], "square": [HOLE], "round": [None]}[hole])
        if form == "old":
            local = [
                self.add(f"POLYLINE('',{refs([*p, p[0]])})") for p in map(self.local, [OUTLINE, HOLE][: 1 + bool(hole)])
            ]
            kind = "ARBITRARY_PROFILE_DEF_WITH_VOIDS" if hole else "ARBITRARY_CLOSED_PROFILE_DEF"
            return self.add(f"{kind}(.AREA.,'',#{local[0]}{f',(#{local[1]})' if hole else ''})")
        inner = [self.polyline(HOLE) if hole == "square" else self.circle()] if hole else []
        return self.bounded(self.boundary(self.polyline(OUTLINE), outer=True), *map(self.boundary, inner))

    def local(self, points):
        return [self.add(f"CARTESIAN_POINT('',({self.k * x},{self.k * y}))") for x, y in points]

    def extruded(self, form, hole=None, along=(0, 0, 1), depth=DEPTH):
        area, depth = self.area(form, hole), self.k * depth
        if form == "old":
            up = self.triple("DIRECTION", along)
            return self.add(f"EXTRUDED_AREA_SOLID('solid',#{area},#{self.flat},#{up},{depth})")
        kind = "FACE" if form == "face" else "AREA"
        return self.add(f"EXTRUDED_{kind}_SOLID('solid',#{area},#{self.way(along)},{depth})")

    def revolved(self, form, angle, hole=None):
        """About the area's y axis, one to the left of it."""
        area = self.area(form, hole)
        if form == "old":
            at, up = self.triple("CARTESIAN_POINT", (-self.k, 0, 0)), self.triple("DIRECTION", (0, 1, 0))
        else:
            at, up = self.at((-1, 0)), self.way((0, 1, 0))
        axis = self.add(f"AXIS1_PLACEMENT('',#{at},#{up})")
        position = f"#{self.flat}," if form == "old" else ""
        kind = "FACE" if form == "face" else "AREA"
        return self.add(f"REVOLVED_{kind}_SOLID('solid',#{area},{position}#{axis},{angle})")

    def box_of(self, points):
        p = np.array([self.world(q) for q in points])
        return [*p.min(0), *p.max(0)]


def written(m, solid, tmp_path, uses=None, **options):
    """The stats, and the solids that OCC finds, one number of threads being as good as another."""
    part = m.part("part", solid)
    if uses:
        m.part("whole", uses=[(part, at) for at in uses])
    src, out = m.write(tmp_path / "in.stp"), tmp_path / "out.stp"
    if m.k != 1:
        src.write_text(src.read_text().replace("SI_UNIT($,.METRE.)", "SI_UNIT(.MILLI.,.METRE.)"))
    stats = [cad.stream_step_to_step(str(src), str(out), num_threads=n, **options) for n in (3, 1)]
    assert stats[0] == stats[1]
    return stats[0], src, out


def left_out(stats):
    assert stats["solids_in"] == stats["solids_out"] + sum(stats["drop_reasons"].values())
    return stats["drop_reasons"]


def in_occ(path):
    found = []
    for s in cad.read_step_shapes(path.read_bytes(), "M"):
        assert cad.is_valid(s.shape)
        found += [(cad.volume(x), cad.bbox(x)) for x in cad.solids(s.shape)]
    return found


def in_ours(path, angle=2.0):
    """The volume of the meshes, positive if they face outwards, in the file's unit. A solid is there once, however
    often it is used."""
    mesh = cad.stream_step_to_meshes(str(path), deflection=0.0, angular_deg=angle)
    t = np.array(mesh.positions, float).reshape(-1, 3)[np.array(mesh.indices, int).reshape(-1, 3)]
    if not len(t):
        return 0.0
    t = t - t[0, 0]
    return float(np.sum(t[:, 0] * np.cross(t[:, 1], t[:, 2]))) / 6.0


FORMS = ["area", "face", "old"]
HOLES = {None: 0.0, "square": 0.5, "round": math.pi * R * R}
every_form = pytest.mark.parametrize("form", FORMS)
new_forms = pytest.mark.parametrize("form", ["area", "face"])


@pytest.mark.parametrize("k", [1.0, 1000.0], ids=["m", "mm"])
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("hole", HOLES)
@every_form
def test_extrusion(form, hole, place, k, tmp_path):
    if (form, hole) == ("old", "round"):
        pytest.skip("a profile definition is read with straight lines only")
    m = Areas(PLACES[place], k)
    stats, src, out = written(m, m.extruded(form, hole), tmp_path)
    volume = (W * H - HOLES[hole]) * DEPTH
    assert (left_out(stats), stats["solids_out"]) == ({}, 1)
    assert (stats["not_brep"], stats["not_exact"], stats["not_kept"], stats["shell_notes"]) == ({}, {}, {}, {})
    ((got, box),) = in_occ(out)
    assert got == pytest.approx(volume, rel=1e-9)
    assert box == pytest.approx(m.box_of([(*p, z) for p in OUTLINE for z in (0, DEPTH)]), abs=1e-6)
    for path in (src, out):
        assert in_ours(path) == pytest.approx(volume * k**3, rel=2e-4)
    assert "'solid'" in out.read_text()


@pytest.mark.parametrize("along", [(0, 0, -1), (0.6, 0, 0.8), (0, 0.6, -0.8), (0, 0, 5)], ids=str)
@new_forms
def test_direction_of_an_extrusion(form, along, tmp_path):
    """It is in the coordinates of the file, not in the plane's, may lean and point down, and has no length."""
    m = Areas(PLACES["turned"])
    _, src, out = written(m, m.extruded(form, "square", along), tmp_path)
    unit = np.array(along) / np.linalg.norm(along)
    ((volume, box),) = in_occ(out)
    assert volume == pytest.approx(1.5 * DEPTH * abs(unit[2]), rel=1e-9)
    assert box == pytest.approx(m.box_of([np.array([*p, 0]) + t * unit for p in OUTLINE for t in (0, DEPTH)]), abs=1e-6)
    assert in_ours(src) == pytest.approx(volume, rel=1e-5)


@pytest.mark.parametrize("written_as", ["simple", "complex"])
def test_outline_of_arcs(written_as, tmp_path):
    """A slot: two lines and two half circles, one of each against its curve, with ends by point and by parameter."""
    m = Areas(PLACES["turned"])
    right, left = m.circle((2, 0.5), 0.5), m.circle((0, 0.5), 0.5)
    a, c, d = (m.at(p) for p in ((0, 0), (2, 1), (0, 1)))
    vector = m.add(f"VECTOR('',#{m.way((1, 0, 0))},2.)")
    low = m.add(f"LINE('',#{a},#{vector})")
    q = math.pi / 2
    curves = [
        (m.add(f"TRIMMED_CURVE('',#{low},(PARAMETER_VALUE(0.)),(PARAMETER_VALUE(1.)),.T.,.PARAMETER.)"), "T"),
        (m.add(f"TRIMMED_CURVE('',#{right},(PARAMETER_VALUE({-q})),(PARAMETER_VALUE({q})),.T.,.PARAMETER.)"), "T"),
        (m.add(f"POLYLINE('',(#{d},#{c}))"), "F"),
        (m.add(f"TRIMMED_CURVE('',#{left},(#{a}),(#{d}),.F.,.CARTESIAN.)"), "F"),
    ]
    parts = [m.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.{way}.,#{curve})") for curve, way in curves]
    if written_as == "simple":
        outline = m.add(f"OUTER_BOUNDARY_CURVE('',{refs(parts)},.F.)")
    else:
        outline = m.add(f"(BOUNDARY_CURVE()COMPOSITE_CURVE({refs(parts)},.F.)CURVE()REPRESENTATION_ITEM(''))")
    solid = m.add(f"EXTRUDED_AREA_SOLID('solid',#{m.bounded(outline)},#{m.way((0, 0, 1))},{DEPTH})")
    stats, src, out = written(m, solid, tmp_path)
    volume = (2 + math.pi / 4) * DEPTH
    assert left_out(stats) == {}
    assert [v for v, _ in in_occ(out)] == [pytest.approx(volume, rel=1e-9)]
    assert in_ours(src) == pytest.approx(volume, rel=2e-4)


@every_form
def test_used_twice(form, tmp_path):
    m = Areas()
    stats, src, out = written(m, m.extruded(form, "square"), tmp_path, uses=[MOVED, TURNED])
    assert (left_out(stats), stats["solids_out"], stats["instances_out"]) == ({}, 1, 2)
    assert out.read_text().count("=MANIFOLD_SOLID_BREP(") == 1
    assert [v for v, _ in in_occ(out)] == [pytest.approx(4.5, rel=1e-9)] * 2
    assert in_ours(src) == pytest.approx(4.5, rel=1e-5)
    assert by_stream(out) == by_stream(src) and len(by_stream(out)) == 2


@pytest.mark.parametrize("make", ["extruded", "revolved"])
@new_forms
def test_mirrored(form, make, tmp_path):
    """What the reader makes of a form, written in its place and in a mirror's."""
    m = Areas(PLACES["turned"])
    _, src, _ = written(m, m.extruded(form, "square") if make == "extruded" else m.revolved(form, 1.0), tmp_path)
    ((blob, _),) = cad.StepNgeomStream(str(src))
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
    places = [[float(v) for v in t.T.reshape(-1)] for t in (np.eye(4), mirror)]
    out = tmp_path / "mirrored.stp"
    stats = cad.stream_ngeom_to_step([("part", bytes(blob), None, places)], str(out))
    assert stats["drop_reasons"] == {}
    volume = 4.5 if make == "extruded" else 4.0
    assert in_ours(out) == pytest.approx(2 * volume, rel=5e-4)
    if make == "extruded":
        (one, here), (other, there) = in_occ(out)
        assert (one, other) == (pytest.approx(volume), pytest.approx(volume))
        assert min(here[0], there[0]) == pytest.approx(-max(here[3], there[3]), abs=1e-6)


@pytest.mark.parametrize("native", [False, True])
@every_form
def test_native_solids(form, native, tmp_path):
    """On request an extrusion is a definition, in the form that has a position."""
    m = Areas(PLACES["turned"])
    stats, _, out = written(m, m.extruded(form), tmp_path, native_solids=native)
    kinds = re.findall(r"=(EXTRUDED_AREA_SOLID|MANIFOLD_SOLID_BREP)\(", out.read_text())
    assert kinds == ["EXTRUDED_AREA_SOLID" if native else "MANIFOLD_SOLID_BREP"]
    assert stats["not_brep"] == ({"EXTRUDED_AREA_SOLID": 1} if native else {})
    assert in_ours(out) == pytest.approx(W * H * DEPTH, rel=1e-5)


@pytest.mark.parametrize("angle", [1.0, 2 * math.pi], ids=["part", "full"])
@pytest.mark.parametrize("place", PLACES)
@every_form
def test_revolved(form, place, angle, tmp_path):
    """It has no faces in the file yet, which `not_brep` says."""
    m = Areas(PLACES[place])
    stats, src, out = written(m, m.revolved(form, angle, "square"), tmp_path)
    assert (left_out(stats), stats["not_brep"]) == ({}, {"REVOLVED_AREA_SOLID": 1})
    for path in (src, out):  # Pappus: the centre is 2 from the axis
        assert in_ours(path) == pytest.approx(1.5 * 2 * angle, rel=5e-4)


def test_angle_in_degrees(tmp_path):
    m = Areas()
    solid = m.revolved("area", 90.0)
    m.part("part", solid)
    src, out = m.write(tmp_path / "in.stp"), tmp_path / "out.stp"
    degree = (
        "#6=(CONVERSION_BASED_UNIT('DEGREE',#9001)NAMED_UNIT(#9002)PLANE_ANGLE_UNIT());\n"
        "#9001=PLANE_ANGLE_MEASURE_WITH_UNIT(PLANE_ANGLE_MEASURE(0.0174532925199433),#9003);\n"
        "#9002=DIMENSIONAL_EXPONENTS(0.,0.,0.,0.,0.,0.,0.);\n"
        "#9003=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));"
    )
    src.write_text(src.read_text().replace("#6=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));", degree))
    cad.stream_step_to_step(str(src), str(out))
    for path in (src, out):
        assert in_ours(path) == pytest.approx(2 * 2 * math.pi / 2, rel=5e-4)


@pytest.mark.parametrize("tree", [False, True], ids=["alone", "CSG_SOLID"])
def test_sphere(tree, tmp_path):
    m = Areas()
    solid = m.add(f"SPHERE('ball',0.5,#{m.at((1, 2, 3))})")
    if tree:
        solid = m.add(f"CSG_SOLID('ball',#{solid})")
    stats, src, out = written(m, solid, tmp_path, uses=[MOVED, TURNED])
    assert (left_out(stats), stats["not_brep"], stats["not_kept"]) == ({}, {"CSG_SOLID": 1}, {})
    for path in (src, out):
        assert in_ours(path) == pytest.approx(math.pi / 6, rel=2e-3)
    assert by_stream(out) == by_stream(src) and len(by_stream(out)) == 2
    again = cad.stream_step_to_step(str(out), str(tmp_path / "again.stp"))
    assert (left_out(again), again["solids_out"]) == ({}, 1)


def test_operands_of_a_boolean(tmp_path):
    m = Areas()
    ball = m.add(f"SPHERE('',0.4,#{m.at((1, 0.5, 1.5))})")
    solid = m.add(f"BOOLEAN_RESULT('',.DIFFERENCE.,#{m.extruded('face')},#{ball})")
    stats, src, out = written(m, m.add(f"CSG_SOLID('cut',#{solid})"), tmp_path)
    assert (left_out(stats), stats["solids_out"]) == ({}, 1)
    for path in (src, out):
        assert in_ours(path) == pytest.approx(6 - 4 / 3 * math.pi * 0.4**3, rel=1e-3)


# -- what isn't read ------------------------------------------------------------------------------------------


def curved(m):
    surface = m.add(f"CYLINDRICAL_SURFACE('',#{m.flat},1.)")
    return m.add(f"EXTRUDED_FACE_SOLID('',#{m.flat_face(OUTLINE, surface=surface)},#{m.way((0, 0, 1))},1.)")


def endless(m):
    area = m.add(f"CURVE_BOUNDED_SURFACE('',#{m.plane},(),.T.)")
    return m.add(f"EXTRUDED_AREA_SOLID('',#{area},#{m.way((0, 0, 1))},1.)")


def opened(m):
    line = m.add(f"POLYLINE('',{refs([m.at(p) for p in OUTLINE])})")
    return m.add(f"EXTRUDED_AREA_SOLID('',#{m.bounded(m.boundary(line))},#{m.way((0, 0, 1))},1.)")


def lifted(m):
    line = m.add(f"POLYLINE('',{refs([m.at(p) for p in [(0, 0, 1), (1, 0, 1), (0, 1, 1), (0, 0, 1)]])})")
    return m.add(f"EXTRUDED_AREA_SOLID('',#{m.bounded(m.boundary(line))},#{m.way((0, 0, 1))},1.)")


def about(m, at, up):
    axis = m.add(f"AXIS1_PLACEMENT('',#{m.at(at)},#{m.way(up)})")
    return m.add(f"REVOLVED_AREA_SOLID('',#{m.area('area')},#{axis},1.)")


UNREAD = {
    "extrusion:area-not-flat": curved,
    "extrusion:area-without-outline": endless,
    "extrusion:outline-open": opened,
    "extrusion:outline-off-its-plane": lifted,
    "extrusion:no-height": lambda m: m.extruded("area", along=(1, 0, 0)),
    "extrusion:area-of-another-kind": lambda m: m.add(f"EXTRUDED_AREA_SOLID('',#{m.plane},#{m.way((0, 0, 1))},1.)"),
    "revolve:area-across-its-axis": lambda m: about(m, (1, 0), (0, 1, 0)),
    "revolve:axis-off-its-plane": lambda m: about(m, (-1, 0), (0, 0, 1)),
    "not-read:BLOCK": lambda m: m.add(f"CSG_SOLID('',#{m.add(f'BLOCK({chr(39) * 2},#{m.flat},1.,1.,1.)')})"),
}


@pytest.mark.parametrize("why", UNREAD)
def test_what_is_not_read_has_a_reason(why, tmp_path):
    m = Areas(PLACES["turned"])
    stats, src, _ = written(m, UNREAD[why](m), tmp_path)
    assert (left_out(stats), stats["solids_in"], stats["not_kept"]) == ({why: 1}, 1, {"PRODUCT": 1})
    assert in_ours(src) == 0


def test_one_reason_for_a_solid_with_several(tmp_path):
    """Both faces of it lack their outlines."""
    m = Areas()
    faces = [m.add(f"ADVANCED_FACE('',(),#{m.plane},.{way}.)") for way in "TF"]
    solid = m.add(f"MANIFOLD_SOLID_BREP('',#{m.add(f'CLOSED_SHELL({chr(39) * 2},{refs(faces)})')})")
    stats, _, _ = written(m, solid, tmp_path)
    assert (left_out(stats), stats["solids_in"], stats["faces_dropped"]) == ({"face:no-bounds": 1}, 1, 2)


@pytest.mark.parametrize("what", ["solid", "curve"])
def test_mapped_items(what, tmp_path):
    """Each places a solid, which is written once; one of a curve is counted."""
    m = Areas()
    item = m.extruded("area") if what == "solid" else m.polyline(OUTLINE)
    rep = m.add(f"SHAPE_REPRESENTATION('',(#{m.origin},#{item}),#9)")
    source = m.add(f"REPRESENTATION_MAP(#{m.origin},#{rep})")
    mapped = [m.add(f"MAPPED_ITEM('',#{source},#{m.axis((5 * k, 0, 0))})") for k in range(2)]
    stats, _, _ = written(m, m.body("body"), tmp_path)
    m.add(f"SHAPE_REPRESENTATION('',{refs(mapped)},#9)")
    stats = cad.stream_step_to_step(str(m.write(tmp_path / "in.stp")), str(tmp_path / "out.stp"))
    if what == "solid":
        assert (left_out(stats), stats["not_kept"]) == ({}, {})
        assert (stats["solids_in"], stats["solids_out"], stats["instances_out"]) == (3, 3, 3)
        assert (tmp_path / "out.stp").read_text().count("MANIFOLD_SOLID_BREP(") == 2
    else:
        assert (left_out(stats), stats["not_kept"]) == ({}, {"MAPPED_ITEM": 2, "POLYLINE": 1})
