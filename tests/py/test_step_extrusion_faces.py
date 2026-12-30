"""An extrusion in a STEP file is a closed B-rep with exact faces, in which a CAD kernel finds a solid.

It used to be an EXTRUDED_AREA_SOLID over a profile definition, which AP242 doesn't have: OCC finds no solid in that, and
says nothing. One with a hole was written as faces already, but its arcs as chords.

The sections are made here from lines and curves, so that area, box and faces are known by formula. What is written is
measured with OCC and read back by the native reader.
"""

import math
import re
import struct

import numpy as np
import pytest
from ngeom_blob import (
    BOOLEAN_RESULT,
    CIRCLE,
    EDGE_CURVE,
    EDGE_LOOP,
    EXTRUDED_SOLID,
    FACE_BOUND,
    ORIENTED_EDGE,
    Ngeom,
)

cad = pytest.importorskip("adacpp.cad")

HYPERBOLA, ELLIPSE, BSPLINE_CURVE = 12, 21, 22
LENGTH = 3.0
RED = (1.0, 0.0, 0.0, 1.0)


# -- outlines ----------------------------------------------------------------------------------------------------
# A side is a line (a, b) or a stretch of a conic (centre, p, q, t0, t1): centre + p cos t + q sin t.


def line(a, b):
    return np.array(a, float), np.array(b, float)


def conic(centre, rx, ry, t0, t1, turn=0.0):
    c, s = math.cos(turn), math.sin(turn)
    return np.array(centre, float), rx * np.array([c, s]), ry * np.array([-s, c]), t0, t1


def circle(r, centre=(0, 0)):
    return [conic(centre, r, r, 0.0, 2 * math.pi)]


def at(side, t):
    c, p, q = side[:3]
    return c + p * math.cos(t) + q * math.sin(t)


def ends(side):
    return side if len(side) == 2 else (at(side, side[3]), at(side, side[4]))


def polygon(points, radii=0.0):
    """The outline through `points`, with an arc of its radius in each corner."""
    n = len(points)
    radii = np.broadcast_to(radii, n)
    points = np.array(points, float)
    into, arcs = [], []
    for i, r in enumerate(radii):
        a, b = points[i - 1] - points[i], points[(i + 1) % n] - points[i]
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        if not r:
            arcs.append(None)
            into.append((points[i], points[i]))
            continue
        half = 0.5 * math.acos(np.dot(a, b))
        centre = points[i] + (a + b) / np.linalg.norm(a + b) * r / math.sin(half)
        tangent = [points[i] + v * r / math.tan(half) for v in (a, b)]
        t0, t1 = (math.atan2(*(t - centre)[::-1]) for t in tangent)
        way = 1 if a[0] * b[1] - a[1] * b[0] < 0 else -1  # a left turn is counter-clockwise
        arcs.append(conic(centre, r, r, t0, t0 + way * ((way * (t1 - t0)) % (2 * math.pi))))
        into.append(tangent)
    out = []
    for i in range(n):
        out += [arcs[i]] if arcs[i] else []
        out.append(line(into[i][1], into[(i + 1) % n][0]))
    return out


def backwards(outline):
    turned = []
    for s in reversed(outline):
        turned.append((s[1], s[0]) if len(s) == 2 else (*s[:3], s[4], s[3]))
    return turned


def area(outline):
    total = 0.0
    for s in outline:
        a, b = ends(s)
        total += a[0] * b[1] - a[1] * b[0]
        if len(s) > 2:
            c, p, q, t0, t1 = s
            chord = np.cross(np.append(a - c, 0), np.append(b - c, 0))[2]
            total += (p[0] * q[1] - p[1] * q[0]) * (t1 - t0) - chord
    return abs(total) / 2


def box(outline, m, depth):
    """Of the outline and its copy at `depth` (a vector), placed by the 4x4 m."""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    lift = lambda v: m[:3, :2] @ v
    for s in outline:
        found = [*ends(s)]
        if len(s) > 2:
            _, p, q, t0, t1 = s
            for pk, qk in zip(lift(p), lift(q)):  # where a coordinate has its extremes
                for t in (math.atan2(qk, pk), math.atan2(qk, pk) + math.pi):
                    t = min(t0, t1) + (t - min(t0, t1)) % (2 * math.pi)
                    if t <= max(t0, t1):
                        found.append(at(s, t))
        for p in found:
            for d in (np.zeros(3), m[:3, :3] @ depth):
                low, high = np.minimum(low, lift(p) + m[:3, 3] + d), np.maximum(high, lift(p) + m[:3, 3] + d)
    return np.array([low, high])


def rectangle(w, h):
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]


W, H, WEB, FLANGE = 0.2, 0.4, 0.01, 0.016
EYE = [(-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, FLANGE - H / 2), (WEB / 2, FLANGE - H / 2)]
EYE += [(WEB / 2, H / 2 - FLANGE), (W / 2, H / 2 - FLANGE)]
EYE = [*EYE, *((-x, -y) for x, y in EYE)]
FILLETS = [0.02 if abs(x) == WEB / 2 else 0 for x, _ in EYE]
ELL = [(0, 0), (0.1, 0), (0.1, 0.01), (0.01, 0.01), (0.01, 0.2), (0, 0.2)]
CHANNEL = [(0, 0), (0.1, 0), (0.1, 0.01), (0.01, 0.01), (0.01, 0.19), (0.1, 0.19), (0.1, 0.2), (0, 0.2)]
BULB = polygon([(0, 0), (0.01, 0), (0.01, 0.17), (0.04, 0.19), (0.04, 0.2), (0, 0.2)], [0, 0, 0.02, 0.004, 0.004, 0])

# the outlines, the outer one first, and the number of faces: a full circle or ellipse gives two halves
SECTIONS = {
    "rectangle": ([polygon(rectangle(0.01, 0.2))], 6),
    "I": ([polygon(EYE)], 14),
    "I with fillets": ([polygon(EYE, FILLETS)], 18),
    "I with fillets, clockwise": ([backwards(polygon(EYE, FILLETS))], 18),
    "angle": ([polygon(ELL)], 8),
    "channel": ([polygon(CHANNEL)], 10),
    "bulb": ([BULB], 11),
    "hollow rectangle with round corners": (
        [polygon(rectangle(0.2, 0.4), 0.03), polygon(rectangle(0.18, 0.38), 0.02)],
        18,
    ),
    "tube": ([circle(0.3), circle(0.28)], 6),
    "tube, both alike": ([circle(0.3), backwards(circle(0.28))], 6),
    "thin tube": ([circle(0.3), circle(0.2998)], 6),
    "bar": ([circle(0.3)], 4),
    "ellipse": ([[conic((0.1, 0.2), 0.3, 0.2, 0.0, 2 * math.pi, turn=0.4)]], 4),
    "tall ellipse": ([[conic((0, 0), 0.1, 0.3, 1.0, 1.0 + 2 * math.pi)]], 4),
    "part of an ellipse": ([[s := conic((0, 0), 0.3, 0.2, 0.5, 5.5), line(ends(s)[1], ends(s)[0])]], 5),
    "plate with holes": ([polygon(rectangle(1, 0.6)), circle(0.1, (-0.3, 0)), circle(0.05, (0.3, 0.1))], 10),
}
every_section = pytest.mark.parametrize("name", SECTIONS)


# -- records -----------------------------------------------------------------------------------------------------


def edge(g, a, b, curve=-1, same_sense=1):
    flat = [*a, 0.0][:3] + [*b, 0.0][:3]
    e = g.add(EDGE_CURVE, struct.pack("<6dii", *flat, curve, same_sense))
    return g.add(ORIENTED_EDGE, struct.pack("<iiiidd", e, 1, 0, 0, 0.0, 0.0))


def edges_bound(g, oriented):
    loop = g.add(EDGE_LOOP, struct.pack(f"<i{len(oriented)}i", len(oriented), *oriented))
    return g.add(FACE_BOUND, struct.pack("<ii", loop, 1))


def bound(g, outline, k=1.0):
    oriented = []
    for s in outline:
        a, b = (k * p for p in ends(s))
        if len(s) == 2:
            oriented.append(edge(g, a, b))
            continue
        c, p, q, t0, t1 = s
        frame = g.placement3((*(k * c), 0), (0, 0, 1), (*p, 0))
        rx, ry = k * np.linalg.norm(p), k * np.linalg.norm(q)
        curve = g.add(CIRCLE, struct.pack("<id", frame, rx)) if rx == ry else None
        curve = g.add(ELLIPSE, struct.pack("<idd", frame, rx, ry)) if curve is None else curve
        oriented.append(edge(g, a, b if abs(t1 - t0) < 6.28 else a, curve, int(t1 > t0)))
    return edges_bound(g, oriented)


def extrusion(g, bounds, depth=LENGTH, direction=(0, 0, 1), loc=(0, 0, 0), axis=(0, 0, 1), ref=(1, 0, 0)):
    head = struct.pack("<ii", g.profile(bounds), g.placement3(loc, axis, ref))
    return g.add(EXTRUDED_SOLID, head + struct.pack("<4d", *direction, depth))


def section(name, k=1.0, **more):
    g = Ngeom()
    return g.blob(extrusion(g, [bound(g, o, k) for o in SECTIONS[name][0]], depth=k * LENGTH, **more))


def write(tmp_path, blob, places=(), colour=None, unit=1.0, **more):
    out = tmp_path / "out.stp"
    record = ("part", blob, colour, [[float(v) for v in m.T.reshape(-1)] for m in places])
    stats = cad.stream_ngeom_to_step([record], str(out), unit_scale=unit, **more)
    assert (stats["solids_out"], stats["drop_reasons"], stats["shell_notes"]) == (1, {}, {})
    return stats, out


def solids(path):
    """The shapes that OCC finds, each one a single valid solid."""
    found = list(cad.read_step_shapes(path.read_bytes()))
    for s in found:
        assert len(cad.solids(s.shape)) == 1 and cad.is_valid(s.shape)
    return found


def same_box(shape, want, tol):
    got = np.array(cad.bbox(shape)).reshape(2, 3)
    assert np.abs(got - want).max() < tol


def native_volume(path):
    mesh = cad.stream_step_to_meshes(str(path), deflection=0.0, angular_deg=4.0)  # arcs lose 8e-4 of their area
    t = np.array(mesh.positions, float).reshape(-1, 3)[np.array(mesh.indices, int).reshape(-1, 3)]
    t = t - t[0, 0]  # signed: positive if the faces look outwards
    return float(np.sum(t[:, 0] * np.cross(t[:, 1], t[:, 2]))) / 6.0


def section_area(name):
    outer, *holes = (area(o) for o in SECTIONS[name][0])
    return outer - sum(holes)


def affine(m, move=(0, 0, 0)):
    a = np.eye(4)
    a[:3, :3] = m
    a[:3, 3] = move
    return a


TURN = np.array([[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]])
TURN = TURN @ np.array([[5 / 13, -12 / 13, 0], [12 / 13, 5 / 13, 0], [0, 0, 1]])
PLACES = {
    "turned": [affine(TURN, (5, -2, 7))],
    "mirrored": [affine(TURN @ np.diag([-1.0, 1, 1]), (1, 2, 3))],
    "scaled": [affine(2.5 * TURN, (1, 2, 3))],
    "scaled and mirrored": [affine(-0.5 * TURN)],
    "sheared": [affine([[1, 0.6, 0], [0, 0.8, 0.1], [0, 0, 1.5]], (1, 2, 3))],
    "twice": [affine(TURN, (5, -2, 7)), affine(np.diag([1.0, -1, 1]), (-5, 0, 0))],
}


# -- what is written ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("unit", [1.0, 0.001], ids=["m", "mm"])
@every_section
def test_exact_faces(name, unit, tmp_path):
    outlines, faces = SECTIONS[name]
    stats, out = write(tmp_path, section(name, 1 / unit), colour=RED, unit=unit)
    (shape,) = solids(out)
    volume = section_area(name) * LENGTH
    assert len(cad.faces(shape.shape)) == faces
    assert cad.volume(shape.shape) == pytest.approx(volume, rel=1e-6)
    same_box(shape.shape, box(outlines[0], np.eye(4), (0, 0, LENGTH)), 2e-6)
    assert (shape.name, shape.has_color, tuple(shape.color)) == ("part", True, RED[:3])
    assert native_volume(out) * unit**3 == pytest.approx(volume, abs=1e-3 * area(outlines[0]) * LENGTH)
    assert (stats["not_brep"], stats["not_exact"]) == ({}, {})
    text = out.read_text()
    assert "PROFILE_DEF" not in text and "EXTRUDED_AREA_SOLID" not in text and "POLYLINE" not in text


@pytest.mark.parametrize("place", PLACES)
@every_section
def test_placements(name, place, tmp_path):
    outlines, faces = SECTIONS[name]
    stats, out = write(tmp_path, section(name), PLACES[place], colour=RED)
    found = solids(out)
    assert len(found) == len(PLACES[place]) and (stats["not_brep"], stats["not_exact"]) == ({}, {})
    for shape, m in zip(found, PLACES[place]):
        want = section_area(name) * LENGTH * abs(np.linalg.det(m[:3, :3]))
        assert len(cad.faces(shape.shape)) == faces
        assert cad.volume(shape.shape) == pytest.approx(want, rel=1e-6)
        same_box(shape.shape, box(outlines[0], m, (0, 0, LENGTH)), 5e-6)  # placements are 32-bit floats
        assert (shape.name, tuple(shape.color)) == ("part", RED[:3])
    if place != "sheared" and "ellipse" not in name:
        assert "EXTRUSION" not in out.read_text()  # circles stay circles


@pytest.mark.parametrize("direction", [(0.6, 0, 0.8), (0.0, -0.6, 0.8), (0, 0, -1), (0.48, 0.6, -0.64)], ids=str)
@every_section
def test_directions(name, direction, tmp_path):
    outlines, faces = SECTIONS[name]
    _, out = write(tmp_path, section(name, direction=direction))
    (shape,) = solids(out)
    volume = section_area(name) * LENGTH * abs(direction[2])
    assert len(cad.faces(shape.shape)) == faces
    assert cad.volume(shape.shape) == pytest.approx(volume, rel=1e-6)
    same_box(shape.shape, box(outlines[0], np.eye(4), LENGTH * np.array(direction)), 2e-6)
    assert native_volume(out) == pytest.approx(volume, abs=1e-3 * area(outlines[0]) * LENGTH)


@pytest.mark.parametrize("name", ["I with fillets", "bulb", "hollow rectangle with round corners"])
def test_corners_rounded_to_a_micrometre(name, tmp_path, monkeypatch):
    exact = edge
    monkeypatch.setitem(globals(), "edge", lambda g, a, b, *more: exact(g, np.round(a, 6), np.round(b, 6), *more))
    moved = [
        [(s[0] + 1 / 3e4, s[1] + 1 / 3e4) if len(s) == 2 else (s[0] + 1 / 3e4, *s[1:]) for s in o]
        for o in SECTIONS[name][0]
    ]
    g = Ngeom()
    stats, out = write(tmp_path, g.blob(extrusion(g, [bound(g, o) for o in moved])))
    (shape,) = solids(out)
    assert (stats["not_exact"], len(cad.faces(shape.shape))) == ({}, SECTIONS[name][1])
    assert cad.volume(shape.shape) == pytest.approx(section_area(name) * LENGTH, rel=3e-4)


ARCH = 1.2  # the area under it: the integral of 3t(1-t) times x'


def arch(g, end_knots=4, weights=()):
    """A cubic from (1, 0) to (-1, 0) and its chord; `end_knots`: the multiplicity of its last knot."""
    control = [(1.0, 0.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, 0.0)]
    flat = [v for x, y in control for v in (x, y, 0.0)]
    more = struct.pack(f"<i{len(weights)}d", len(weights), *weights)
    curve = g.add(BSPLINE_CURVE, struct.pack("<iiii12di2d2i", 3, 0, 0, 4, *flat, 2, 0.0, 1.0, 4, end_knots) + more)
    return edges_bound(g, [edge(g, (-1, 0), (1, 0)), edge(g, (1, 0), (-1, 0), curve)])


def test_a_spline_in_the_outline(tmp_path):
    g = Ngeom()
    stats, out = write(tmp_path, g.blob(extrusion(g, [arch(g)])))
    (shape,) = solids(out)
    assert cad.volume(shape.shape) == pytest.approx(ARCH * LENGTH, rel=1e-6)
    assert len(cad.faces(shape.shape)) == 4 and stats["not_exact"] == {}


@pytest.mark.parametrize("weights", [(), (1.0, 1.0, 1.0, 1.0), (1.0, 0.8, 0.8, 1.0)], ids=str)
def test_a_hole_under_a_spline(weights, tmp_path):
    """Its control points are the corners of a rectangle that has the hole's top in it."""
    volumes = []
    for holes in ([], [circle(0.1, (0, 0.3))], [circle(0.1, (0, 0.55))]):
        g = Ngeom()
        stats, out = write(tmp_path, g.blob(extrusion(g, [arch(g, weights=weights), *(bound(g, h) for h in holes)])))
        (shape,) = solids(out)
        assert (stats["not_brep"], stats["not_exact"]) == ({}, {})
        volumes.append(cad.volume(shape.shape))
    if len(set(weights)) < 2:
        assert volumes[0] == pytest.approx(ARCH * LENGTH, rel=1e-6)
    assert volumes[1:] == pytest.approx([volumes[0] - math.pi * 0.1**2 * LENGTH] * 2, rel=1e-6)


@pytest.mark.parametrize("end_knots", [3, 6])
def test_a_spline_with_another_number_of_knots(end_knots, tmp_path):
    """The readers take one without its last knot, or with more; OCC finds a volume of 8e100 in the former."""
    g = Ngeom()
    stats, out = write(tmp_path, g.blob(extrusion(g, [arch(g, end_knots), bound(g, circle(0.1, (0, 0.3)))])))
    (shape,) = solids(out)
    assert cad.volume(shape.shape) == pytest.approx((ARCH - math.pi * 0.1**2) * LENGTH, rel=1e-6)
    assert stats["not_exact"] == {}
    curves = re.findall(r"B_SPLINE_CURVE_WITH_KNOTS\(.*\)", out.read_text())
    assert curves and all("(4,4),(0.,1.)" in c for c in curves)


@pytest.mark.parametrize("inner, degrees", [(0.295, 11.25), (0.2998, 3.0), (0.28, 22.5)])
def test_a_tube_whose_circles_start_apart(inner, degrees, tmp_path):
    g = Ngeom()
    outer = [conic((0, 0), 0.3, 0.3, 0.0, 2 * math.pi, turn=math.radians(degrees))]
    stats, out = write(tmp_path, g.blob(extrusion(g, [bound(g, outer), bound(g, circle(inner))])))
    (shape,) = solids(out)
    assert cad.volume(shape.shape) == pytest.approx(math.pi * (0.3**2 - inner**2) * LENGTH, rel=1e-6)
    assert (len(cad.faces(shape.shape)), stats["not_brep"], stats["not_exact"]) == (6, {}, {})


STRETCHES = {"circle of 286 degrees": (1, 1, 0.5, 5.5), "ellipse across its axis": (1, 0.5, -0.1, 6.0)}
STRETCHES["circle of 200 degrees"] = (1, 1, 0.5, 4.0)


@pytest.mark.parametrize("sheared", [False, True])
@pytest.mark.parametrize("stretch", STRETCHES)
def test_more_than_half_a_turn(stretch, sheared, tmp_path):
    side = conic((0, 0), *STRETCHES[stretch])
    outline = [side, line(ends(side)[1], ends(side)[0])]
    places = [affine([[1, 0.6, 0], [0, 0.8, 0.1], [0, 0, 1.5]])] if sheared else []
    g = Ngeom()
    stats, out = write(tmp_path, g.blob(extrusion(g, [bound(g, outline)])), places)
    (shape,) = solids(out)
    volume = area(outline) * LENGTH * (1.2 if sheared else 1.0)
    assert cad.volume(shape.shape) == pytest.approx(volume, rel=1e-6)
    assert native_volume(out) == pytest.approx(volume, rel=1e-3)
    assert (stats["not_brep"], stats["not_exact"]) == ({}, {})


@pytest.mark.parametrize("repeated", [2, 4], ids=["on the way", "the first at the end"])
def test_a_repeated_point_is_no_touching(repeated, tmp_path):
    corners = rectangle(1, 1)
    corners.insert(repeated, corners[repeated % 4])
    g = Ngeom()
    stats, out = write(tmp_path, g.blob(extrusion(g, [g.poly_bound(corners)])))
    (shape,) = solids(out)
    assert cad.volume(shape.shape) == pytest.approx(LENGTH, rel=1e-6)
    assert (len(cad.faces(shape.shape)), stats["not_brep"], stats["not_exact"]) == (6, {}, {})


# -- the length of the direction, which means nothing ------------------------------------------------------------

LONG = [((0, 0, 2.0), 1.0), ((0, 0, 0.001), 1.0), ((1.0, 0, 1.0), math.sqrt(0.5)), ((0, -3.0, -4.0), 0.8)]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("direction, rise", LONG, ids=str)
def test_a_direction_only_points(direction, rise, native, tmp_path):
    _, out = write(tmp_path, section("rectangle", direction=direction), native_solids=native)
    volume = section_area("rectangle") * LENGTH * rise
    assert native_volume(out) == pytest.approx(volume, rel=1e-5)
    if not native:
        (shape,) = solids(out)
        assert cad.volume(shape.shape) == pytest.approx(volume, rel=1e-6)


@pytest.mark.parametrize("direction, rise", LONG, ids=str)
def test_the_direction_of_a_definition_in_the_source_only_points(direction, rise, tmp_path):
    _, source = write(tmp_path, section("rectangle"), native_solids=True)
    given = ",".join(f"{float(v)!r}" for v in direction)
    text, n = re.subn(r"(DIRECTION\('',)\(0\.,0\.,1\.\)(\);\n#\d+=EXTR)", rf"\1({given})\2", source.read_text())
    assert n == 1
    source.write_text(text)
    volume = section_area("rectangle") * LENGTH * rise
    assert native_volume(source) == pytest.approx(volume, rel=1e-5)
    for native in (True, False):
        out = tmp_path / "again.stp"
        cad.stream_step_to_step(str(source), str(out), num_threads=1, native_solids=native)
        assert native_volume(out) == pytest.approx(volume, rel=1e-5)


def mesh_file(tmp_path, blob, name):
    out = tmp_path / f"{name}.stl"
    cad.stream_ngeom_to_mesh([("part", blob, None, [])], str(out), "stl")
    return out.read_bytes()


def test_the_mesh_of_a_longer_direction_is_the_same(tmp_path):
    one, two = (mesh_file(tmp_path, section("I", direction=(0, 0, z)), str(z)) for z in (1, 2))
    assert len(one) > 1000 and one[80:] == two[80:]


# -- definitions -------------------------------------------------------------------------------------------------

POLYGON = "extrusion:outline-is-a-polygon"  # in a definition, where the record has a curve


@pytest.mark.parametrize("name", ["rectangle", "I with fillets", "bar"])
def test_native_solids(name, tmp_path):
    stats, out = write(tmp_path, section(name), PLACES["turned"], native_solids=True)
    text = out.read_text()
    assert len(re.findall("=EXTRUDED_AREA_SOLID", text)) == 1 and "BREP" not in text
    not_exact = {} if name == "rectangle" else {POLYGON: 1}
    assert (stats["not_brep"], stats["not_exact"]) == ({"EXTRUDED_AREA_SOLID": 1}, not_exact)


def test_native_solids_of_a_triangle(tmp_path):
    """The very records."""
    g = Ngeom()
    blob = g.blob(extrusion(g, [g.poly_bound([(0, 0), (2, 0), (0, 1)])]))
    _, out = write(tmp_path, blob, native_solids=True)
    lines = out.read_text().splitlines()
    first = next(i for i, text in enumerate(lines) if text.startswith("#19="))
    assert lines[first : first + 12] == [
        "#19=CARTESIAN_POINT('',(0.,0.));",
        "#20=CARTESIAN_POINT('',(2.,0.));",
        "#21=CARTESIAN_POINT('',(0.,1.));",
        "#22=POLYLINE('',(#19,#20,#21,#19));",
        "#23=ARBITRARY_CLOSED_PROFILE_DEF(.AREA.,'',#22);",
        "#24=DIRECTION('',(1.,0.,0.));",
        "#25=DIRECTION('',(0.,0.,1.));",
        "#26=CARTESIAN_POINT('',(0.,0.,0.));",
        "#27=AXIS2_PLACEMENT_3D('',#26,#25,#24);",
        "#28=DIRECTION('',(0.,0.,1.));",
        "#29=EXTRUDED_AREA_SOLID('part',#23,#27,#28,3.);",
        "#30=SHAPE_REPRESENTATION('part',(#13,#29),#9);",
    ]


def test_native_solids_with_a_hole_have_exact_faces(tmp_path):
    stats, out = write(tmp_path, section("tube"), native_solids=True)
    (shape,) = solids(out)
    assert cad.volume(shape.shape) == pytest.approx(section_area("tube") * LENGTH, rel=1e-6)
    assert stats["not_brep"] == {}


def hyperbola(g):
    curve = g.add(HYPERBOLA, struct.pack("<idd", g.placement3(), 1.0, 1.0))
    top, bottom = (math.cosh(1), math.sinh(1)), (math.cosh(1), -math.sinh(1))
    return edges_bound(g, [edge(g, bottom, top, curve), edge(g, top, bottom)])


REFUSED = {
    "outline-of-another-curve": lambda g: [hyperbola(g)],
    "outlines-cross": lambda g: [g.poly_bound([(0, 0), (1, 1), (1, 0), (0, 2)])],
    "degenerate-profile": lambda g: [g.poly_bound([(0, 0), (1, 0), (2, 0)])],
}


@pytest.mark.parametrize("why", REFUSED)
def test_what_has_no_exact_faces_is_counted(why, tmp_path):
    g = Ngeom()
    stats, out = write(tmp_path, g.blob(extrusion(g, REFUSED[why](g))), PLACES["twice"][:1] * 2)
    assert stats["not_brep"] == {"EXTRUDED_AREA_SOLID": 1}
    curved = {POLYGON: 1} if why == "outline-of-another-curve" else {}
    assert stats["not_exact"] == {f"extrusion:{why}": 1, **curved}
    assert out.read_text().count("=EXTRUDED_AREA_SOLID(") == 2


@pytest.mark.parametrize("hole", ["crosses", "lies outside"])
def test_a_hole_that_leaves_no_area_is_counted(hole, tmp_path):
    centre = {"crosses": 0.25, "lies outside": 1.0}[hole]
    g = Ngeom()
    stats, _ = write(tmp_path, g.blob(extrusion(g, [bound(g, circle(0.3)), bound(g, circle(0.1, (centre, 0)))])))
    why = "extrusion:hole-outside" if hole == "lies outside" else "extrusion:outlines-cross"
    assert (stats["not_brep"], stats["not_exact"]) == ({"EXTRUDED_AREA_SOLID": 1}, {why: 1, POLYGON: 1})


def test_a_hole_in_the_notch_of_the_outline_is_counted(tmp_path):
    """In its box, but beside it."""
    g = Ngeom()
    sides = polygon([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)])
    stats, _ = write(tmp_path, g.blob(extrusion(g, [bound(g, sides), bound(g, circle(0.5, (2.5, 2.5)))])))
    not_exact = {"extrusion:hole-outside": 1, POLYGON: 1}
    assert (stats["not_brep"], stats["not_exact"]) == ({"EXTRUDED_AREA_SOLID": 1}, not_exact)


SLIT = [(0, 0), (4, 0), (4, 4), (0, 4), (0, 2), (1, 2), (1, 3), (3, 3), (3, 1), (1, 1), (1, 2), (0, 2)]
TOUCHING = {
    "a slit to a hole": (polygon(SLIT), 12),
    "a slit to a round hole": (
        [
            *polygon(SLIT[:5])[:-1],
            line((0, 2), (1, 2)),
            conic((2, 2), 1, 1, math.pi, -math.pi),
            line((1, 2), (0, 2)),
            line((0, 2), (0, 0)),
        ],
        16 - math.pi,
    ),
    "a corner on a side": (polygon([(0, 0), (4, 0), (4, 4), (2, 0), (0, 4)]), 8),
}


@pytest.mark.parametrize("outline", TOUCHING)
def test_an_outline_that_touches_itself_has_faces_and_is_counted(outline, tmp_path):
    sides, expected = TOUCHING[outline]
    g = Ngeom()
    stats, out = write(tmp_path, g.blob(extrusion(g, [bound(g, sides)])))
    (shape,) = [s.shape for s in cad.read_step_shapes(out.read_bytes())]
    assert (len(cad.solids(shape)), cad.volume(shape)) == (1, pytest.approx(expected * LENGTH, rel=1e-6))
    assert (stats["not_brep"], stats["not_exact"]) == ({}, {"extrusion:outlines-touch": 1})


def test_a_boolean_keeps_its_operands(tmp_path):
    g = Ngeom()
    parts = [extrusion(g, [bound(g, polygon(rectangle(*s)))]) for s in ((1, 1), (0.5, 2))]
    stats, out = write(tmp_path, g.blob(g.add(BOOLEAN_RESULT, struct.pack("<iii", 0, *parts))))
    assert (stats["not_brep"], stats["not_exact"]) == ({"BOOLEAN_RESULT": 1}, {})
    assert out.read_text().count("=EXTRUDED_AREA_SOLID(") == 2


# -- from STEP to STEP -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["I", "tube"])
def test_faces_stay_what_they_are(name, tmp_path):
    _, source = write(tmp_path, section(name), colour=RED)
    out = tmp_path / "again.stp"
    stats = cad.stream_step_to_step(str(source), str(out), num_threads=1)
    (shape,) = solids(out)
    assert cad.volume(shape.shape) == pytest.approx(section_area(name) * LENGTH, rel=1e-6)
    assert (len(cad.faces(shape.shape)), stats["not_brep"]) == (SECTIONS[name][1], {})


@pytest.mark.parametrize("native", [None, True, False])
def test_a_definition_in_the_source(native, tmp_path):
    _, source = write(tmp_path, section("I"), colour=RED, native_solids=True)
    out = tmp_path / "again.stp"
    more = {} if native is None else {"native_solids": native}
    stats = cad.stream_step_to_step(str(source), str(out), num_threads=1, **more)
    assert (stats["solids_out"], stats["not_exact"]) == (1, {})
    if native:
        assert stats["not_brep"] == {"EXTRUDED_AREA_SOLID": 1}
        assert out.read_text().count("=EXTRUDED_AREA_SOLID(") == 1
        return
    (shape,) = solids(out)
    assert cad.volume(shape.shape) == pytest.approx(section_area("I") * LENGTH, rel=1e-6)
    assert (shape.name, tuple(shape.color), stats["not_brep"]) == ("part", RED[:3], {})
