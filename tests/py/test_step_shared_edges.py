"""Face-based solids in STEP: each edge written once, for every face that uses it.

An edge written for each face leaves the faces unconnected, and OCC opens the solid as loose faces. The volume is
right all the same and the compound of faces valid, so the solids and the edges are counted here.

Besides: a face that is a whole sphere was dropped for having no boundary, and the shell of a cavity, or of a second
piece, went into the one CLOSED_SHELL.
"""

import math
import re
import struct
from itertools import pairwise

import numpy as np
import pytest
from ngeom_blob import (
    BOOLEAN_RESULT,
    CIRCLE,
    EDGE_CURVE,
    EDGE_LOOP,
    FACE_BOUND,
    FACE_SURFACE,
    ORIENTED_EDGE,
    PLANE,
    POLY_LOOP,
    Ngeom,
)

cad = pytest.importorskip("adacpp.cad")

COMPOSITE_CURVE, CYLINDER, SPHERE, TORUS, BSPLINE_SURFACE, CONNECTED_FACE_SET = 14, 41, 43, 44, 45, 66
UNIT_BOX = [  # the corners of each face, counter-clockwise from outside
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
    ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
    ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
    ((1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    ((0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)),
]
MIRROR = [[-1.0, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
MIRROR_AND_SCALE = [[2.0, 0, 0, 5], [0, 2, 0, 0], [0, 0, -2, 0], [0, 0, 0, 1]]


# -- records ---------------------------------------------------------------------------------------------


def curve_edge(g, p, q, curve=-1, same_sense=1):
    return g.add(EDGE_CURVE, struct.pack("<6dii", *p, *q, curve, same_sense))


def use(g, edge, along=1):
    return g.add(ORIENTED_EDGE, struct.pack("<iiii", edge, along, 0, 0))


def edge_loop(g, uses):
    return g.add(EDGE_LOOP, struct.pack(f"<{len(uses) + 1}i", len(uses), *uses))


def face(g, surface, loops=(), outwards=1, along=1):
    bounds = [g.add(FACE_BOUND, struct.pack("<ii", loop, along)) for loop in loops]
    n = len(bounds)
    return g.add(FACE_SURFACE, struct.pack(f"<{n + 3}i", surface, outwards, n, *bounds))


def plane(g, at, normal, ref=(1, 0, 0)):
    return g.add(PLANE, struct.pack("<i", g.placement3(at, normal, ref)))


def polygon_face(g, corners, edges="corners", known=None, along=1):
    """`edges`: "corners", a list of points; "ids", edges shared through `known`; "no ids", edges of its own."""
    c = np.array(corners, float)
    n = np.cross(c[1] - c[0], c[2] - c[0])
    surface = plane(g, c[0], n if along else -n, c[1] - c[0])
    if edges == "corners":
        loop = g.add(POLY_LOOP, struct.pack(f"<i{c.size}d", len(c), *c.ravel()))
        return face(g, surface, [loop], along=along)
    uses = []
    for p, q in zip(corners, [*corners[1:], corners[0]], strict=True):
        if edges == "ids" and (q, p) in known:
            uses.append(use(g, known[q, p], 0))
        else:
            known[p, q] = curve_edge(g, p, q)
            uses.append(use(g, known[p, q]))
    return face(g, surface, [edge_loop(g, uses)], along=along)


def box(g, at=(0, 0, 0), size=1.0, edges="corners", inwards=False, turned=()):
    """`turned`: the faces that look the other way than the rest."""
    known, faces = {}, []
    for i, corners in enumerate(UNIT_BOX):
        c = [tuple(a + size * float(x) for a, x in zip(at, p, strict=True)) for p in corners]
        faces.append(polygon_face(g, c[::-1] if inwards != (i in turned) else c, edges, known))
    return faces


def square(lo, hi):
    return [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]


def flat_face(g, loops):
    """A plane face, its outline first and counter-clockwise from outside, the holes clockwise."""
    c = np.array(loops[0], float)
    normal = np.cross(c, np.roll(c, -1, axis=0)).sum(axis=0)
    rings = [g.add(POLY_LOOP, struct.pack(f"<i{3 * len(p)}d", len(p), *np.ravel(p))) for p in loops]
    return face(g, plane(g, c[0], normal, c[1] - c[0]), rings)


def upright(g, z0, z1, outline, holes=(), post=None, turn=None):
    """The outline from z0 to z1, with holes through it. `post`: (outline, z), a post on top of it, up to z.
    `turn`: a rotation of all points."""
    at = lambda ring, z: [(x, y, z) for x, y in ring]
    walls = lambda ring, a, b: [
        [[(*p, a), (*q, a), (*q, b), (*p, b)]] for p, q in zip(ring, ring[1:] + ring[:1], strict=True)
    ]
    faces = [[at(outline[::-1], z0), *(at(h, z0) for h in holes)], *walls(outline, z0, z1)]
    for h in holes:
        faces += walls(h[::-1], z0, z1)
    top = [at(outline, z1), *(at(h[::-1], z1) for h in holes)]
    if post:
        ring, z = post
        top.append(at(ring[::-1], z1))
        faces += [*walls(ring, z1, z), [at(ring, z)]]
    faces.append(top)
    return [flat_face(g, [loop if turn is None else np.array(loop) @ turn.T for loop in f]) for f in faces]


def ball(g, at=(0, 0, 0), r=1.0, outwards=1):
    return face(g, g.add(SPHERE, struct.pack("<id", g.placement3(at), r)), outwards=outwards)


def torus(g, at=(0, 0, 0), major=4.0, minor=1.0):
    return face(g, g.add(TORUS, struct.pack("<idd", g.placement3(at), major, minor)))


def closed_spline(g):
    """Like a torus: a cubic net of 12 by 8 points, closed both ways."""
    points = []
    for i in range(12):
        for j in range(8):
            u, v = 2 * math.pi * i / 11, 2 * math.pi * j / 7
            points += [(3 + math.cos(v)) * math.cos(u), (3 + math.cos(v)) * math.sin(u), math.sin(v)]
    payload = struct.pack("<7i", 3, 3, 1, 1, 0, 12, 8) + struct.pack("<288d", *points)
    for count in (12, 8):
        n = count - 2
        payload += struct.pack(f"<i{n}d{n}i", n, *map(float, range(n)), 4, *[1] * (n - 2), 4)
    return face(g, g.add(BSPLINE_SURFACE, payload + struct.pack("<i", 0)))


def circle(g, z, up=1):
    return g.add(CIRCLE, struct.pack("<id", g.placement3((0, 0, z), (0, 0, up)), 1.0))


def cylinder_surface(g):
    return g.add(CYLINDER, struct.pack("<id", g.placement3(), 1.0))


def cylinder(g, h=2.0):
    """Radius 1, with a seam. No edge is shared by id, but for the seam."""
    a, b = (1.0, 0.0, 0.0), (1.0, 0.0, h)
    seam = curve_edge(g, a, b)
    side = [use(g, curve_edge(g, a, a, circle(g, 0))), use(g, seam)]
    side += [use(g, curve_edge(g, b, b, circle(g, h)), 0), use(g, seam, 0)]
    bottom = [use(g, curve_edge(g, a, a, circle(g, 0, up=-1)))]
    top = [use(g, curve_edge(g, b, b, circle(g, h, up=-1), 0))]
    return [
        face(g, cylinder_surface(g), [edge_loop(g, side)]),
        face(g, plane(g, (0, 0, 0), (0, 0, -1)), [edge_loop(g, bottom)]),
        face(g, plane(g, (0, 0, h), (0, 0, 1)), [edge_loop(g, top)]),
    ]


def cylinder_of_halves(g, h=2.0):
    """Two half circles between the same two points, at both ends. Each face has edges of its own, in its own sense."""
    ends = [(1.0, 0.0), (-1.0, 0.0)]
    faces, bottom, top = [], [], []
    for (x0, y0), (x1, y1) in (ends, ends[::-1]):
        a, b, c, d = (x0, y0, 0.0), (x1, y1, 0.0), (x0, y0, h), (x1, y1, h)
        side = [use(g, curve_edge(g, a, b, circle(g, 0))), use(g, curve_edge(g, b, d))]
        side += [use(g, curve_edge(g, d, c, circle(g, h, up=-1))), use(g, curve_edge(g, a, c), 0)]
        faces.append(face(g, cylinder_surface(g), [edge_loop(g, side)]))
        bottom.insert(0, use(g, curve_edge(g, b, a, circle(g, 0), 0)))
        top.append(use(g, curve_edge(g, c, d, circle(g, h))))
    faces.append(face(g, plane(g, (0, 0, 0), (0, 0, -1)), [edge_loop(g, bottom)]))
    faces.append(face(g, plane(g, (0, 0, h), (0, 0, 1)), [edge_loop(g, top)]))
    return faces


def half_cylinder(g, h=2.0, arc=circle):
    """An arc and its chord between the same two points, at both ends. `arc` makes the curve."""
    a, b, c, d = (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (1.0, 0.0, h), (-1.0, 0.0, h)
    side = [use(g, curve_edge(g, a, b, arc(g, 0))), use(g, curve_edge(g, b, d))]
    side += [use(g, curve_edge(g, c, d, arc(g, h)), 0), use(g, curve_edge(g, c, a))]
    flat = [use(g, curve_edge(g, p, q)) for p, q in ((b, a), (a, c), (c, d), (d, b))]
    bottom = [use(g, curve_edge(g, a, b, arc(g, 0)), 0), use(g, curve_edge(g, a, b))]
    top = [use(g, curve_edge(g, c, d, arc(g, h))), use(g, curve_edge(g, d, c))]
    return [
        face(g, cylinder_surface(g), [edge_loop(g, side)]),
        face(g, plane(g, a, (0, -1, 0)), [edge_loop(g, flat)]),
        face(g, plane(g, a, (0, 0, -1)), [edge_loop(g, bottom)]),
        face(g, plane(g, c, (0, 0, 1)), [edge_loop(g, top)]),
    ]


def shell(g, faces):
    return g.add(CONNECTED_FACE_SET, struct.pack(f"<{len(faces) + 1}i", len(faces), *faces))


def solid(*parts):
    g = Ngeom()
    return g.blob(shell(g, [f for part in parts for f in part(g)]))


# -- files -----------------------------------------------------------------------------------------------


def through_records(tmp_path, blob, *placements):
    out = tmp_path / "records.stp"
    record = ("solid", blob, None, [list(np.ravel(m, order="F")) for m in placements])
    return cad.stream_ngeom_to_step([record], str(out)), out


def through_step(tmp_path, blob, *placements):
    """STEP to STEP, from a source without shared edges: each EDGE_CURVE of the first file is given an id of its
    own for every use."""
    _stats, first = through_records(tmp_path, blob, *placements)
    text = first.read_text()
    records = dict(re.findall(r"^#(\d+)=(EDGE_CURVE\(.*\));$", text, re.MULTILINE))
    copies = []

    def own_edge(m):
        copies.append(f"#{900000 + len(copies)}={records[m[1]]};\n")
        return f"*,*,#{900000 + len(copies) - 1}"

    text = re.sub(r"\*,\*,#(\d+)", own_edge, text)
    source, out = tmp_path / "unshared.stp", tmp_path / "step.stp"
    source.write_text(text.replace("ENDSEC;\nEND-ISO", "".join(copies) + "ENDSEC;\nEND-ISO"))
    return cad.stream_step_to_step(str(source), str(out)), out


def through_ifc(tmp_path, blob, *placements):
    source, out = tmp_path / "source.ifc", tmp_path / "ifc.stp"
    record = ("solid", blob, None, [list(np.ravel(m, order="F")) for m in placements])
    cad.stream_ngeom_to_ifc([record], str(source))
    return cad.stream_ifc_to_step(str(source), str(out)), out


WRITERS = {"records": through_records, "step": through_step, "ifc": through_ifc}
every_writer = pytest.mark.parametrize("write", list(WRITERS.values()), ids=list(WRITERS))


def opened(path):
    """What OCC makes of the file: (solids, faces, edges, volume). All of it has to be valid."""
    shapes = [s.shape for s in cad.read_step_shapes(path.read_bytes())]
    assert all(cad.is_valid(s) for s in shapes)
    count = lambda what: sum(len(what(s)) for s in shapes)
    return count(cad.solids), count(cad.faces), count(cad.edges), sum(cad.volume(s) for s in shapes)


def assert_complete(stats, faces, notes):
    """Nothing is missing from the file. A shell that doesn't close is no loss, and is noted by itself."""
    assert (stats["solids_in"], stats["solids_out"]) == (1, 1)
    assert (stats["faces_in"], stats["faces_out"], stats["faces_dropped"]) == (faces, faces, 0)
    assert (stats["drop_reasons"], stats["shell_notes"]) == ({}, notes)


def edge_uses(path):
    """For each EDGE_CURVE, the ways that the faces run along it, with the flags of their bounds."""
    text = path.read_text()
    loop_sense = {m[1]: m[2] == "T" for m in re.finditer(r"FACE_(?:OUTER_)?BOUND\('',#(\d+),\.([TF])\.\)", text)}
    oriented = {m[1]: (m[2], m[3] == "T") for m in re.finditer(r"#(\d+)=ORIENTED_EDGE\('',\*,\*,#(\d+),\.([TF])", text)}
    uses = {i: [] for i in re.findall(r"#(\d+)=EDGE_CURVE\(", text)}
    for i, edges in re.findall(r"#(\d+)=EDGE_LOOP\('',\((.*)\)\);", text):
        for o in re.findall(r"#(\d+)", edges):
            edge, along = oriented[o]
            uses[edge].append(along == loop_sense[i])
    return list(uses.values())


def assert_closed(path, edges):
    uses = edge_uses(path)
    assert len(uses) == edges
    assert all(sorted(u) == [False, True] for u in uses)


def shell_volumes(path):
    """Of the solids' outer shells, and of their voids: the volumes that the faces enclose, negative if they look into
    it. The flag of a void turns its faces. For plane faces with straight edges."""
    text = path.read_text()
    records = {m[1]: (m[2], m[3]) for m in re.finditer(r"^#(\d+)=(\w+)\((.*)\);$", text, re.MULTILINE)}
    refs = lambda i: re.findall(r"#(\d+)", re.sub("'[^']*'", "", records[i][1]))  # a name can look like one

    def corner(oriented):
        ends = refs(refs(oriented)[0])[:2]
        point = records[refs(ends[0] if records[oriented][1].endswith(".T.") else ends[1])[0]][1]
        return np.array(re.search(r"\(([^()]*)\)", point)[1].split(","), float)

    def bound(i):
        c = [corner(o) for o in refs(refs(i)[0])]
        six = sum(np.dot(c[0], np.cross(p, q)) for p, q in pairwise(c[1:]))
        return six / 6 if records[i][1].endswith(".T.") else -six / 6

    def shell(i):
        if records[i][0] == "ORIENTED_CLOSED_SHELL":
            return shell(refs(i)[0]) * (1 if records[i][1].endswith(".T.") else -1)
        return sum(bound(b) for f in refs(i) for b in refs(f) if "BOUND" in records[b][0])

    breps = [refs(i) for i, (kind, _) in records.items() if kind in ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS")]
    return sorted(shell(outer) for outer, *_ in breps), sorted(shell(v) for _, *voids in breps for v in voids)


def native_mesh(path, step=5.0):
    mesh = cad.stream_step_to_meshes(str(path), deflection=2e-4 * step, angular_deg=step)
    return np.array(mesh.positions, float).reshape(-1, 3)[np.array(mesh.indices, int).reshape(-1, 3)]


def native_volume(path, step=5.0):
    t = native_mesh(path, step)
    return float(np.sum(t[:, 0] * np.cross(t[:, 1], t[:, 2]))) / 6.0


# -- shared edges ----------------------------------------------------------------------------------------


SOLIDS = {  # faces, edges, volume
    "corners": (lambda g: box(g), 6, 12, 1.0),
    "ids": (lambda g: box(g, edges="ids"), 6, 12, 1.0),
    "no ids": (lambda g: box(g, edges="no ids"), 6, 12, 1.0),
    "far from the origin": (lambda g: box(g, at=(1e5, 1e5, 0)), 6, 12, 1.0),
    "small": (lambda g: box(g, size=1e-3), 6, 12, 1e-9),
    "seam": (cylinder, 3, 3, 2 * math.pi),
    "half circles": (cylinder_of_halves, 4, 6, 2 * math.pi),
    "arc and chord": (half_cylinder, 4, 6, math.pi),
}


@every_writer
@pytest.mark.parametrize("kind", list(SOLIDS))
def test_a_solid_opens_as_one_solid(kind, write, tmp_path):
    build, faces, edges, volume = SOLIDS[kind]
    stats, path = write(tmp_path, solid(build))
    assert_complete(stats, faces, {})
    assert_closed(path, edges)
    assert opened(path) == (1, faces, edges, pytest.approx(volume, rel=1e-6))
    assert native_volume(path) == pytest.approx(volume, rel=3e-3)
    assert b"POLY_LOOP" not in path.read_bytes()


@every_writer
@pytest.mark.parametrize("placement", [MIRROR, MIRROR_AND_SCALE], ids=["mirror", "mirror and scale"])
@pytest.mark.parametrize("kind", ["corners", "ids", "half circles"])
def test_placed_solids(kind, placement, write, tmp_path):
    build, faces, edges, volume = SOLIDS[kind]
    volume *= abs(np.linalg.det(np.array(placement)[:3, :3]))
    _, path = write(tmp_path, solid(build), placement)
    assert_closed(path, edges)
    assert opened(path) == (1, faces, edges, pytest.approx(volume, rel=1e-6))
    assert native_volume(path) == pytest.approx(volume, rel=3e-3)


@pytest.mark.parametrize("gap", [0.0, 1e-9, 1e-8])
def test_corners_a_rounding_error_apart_are_one_vertex(gap, tmp_path):
    rng = np.random.default_rng(1)

    def rounded(g):
        return [polygon_face(g, [tuple(np.array(p) + gap * rng.uniform(-1, 1, 3)) for p in c]) for c in UNIT_BOX]

    _, path = through_records(tmp_path, solid(rounded))
    assert_closed(path, 12)
    assert opened(path)[0] == 1


CUT = 5e-8  # a corner cut off by that, where the tolerance is 1.7e-7
CUT_CORNER = [(0, 0), (1, 0), (1, 1 - CUT), (1 - CUT, 1), (0, 1)]


def cut_prism(g, turn=0, edges="corners", first=0, size=1.0):
    """Five corners below and above, given alike by all faces. `turn`: the corner that each ring starts with,
    `first`: the face that comes first."""
    known = {}
    turned = lambda ring, n: ring[n % len(ring) :] + ring[: n % len(ring)]
    ring = turned(CUT_CORNER, turn)
    rings = [[(x, y, 0.0) for x, y in ring[::-1]], [(x, y, 1.0) for x, y in ring]]
    for (x0, y0), (x1, y1) in zip(ring, turned(ring, 1), strict=True):
        rings.append(turned([(x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, 1.0), (x0, y0, 1.0)], turn))
    faces = []
    for r in turned([[tuple(size * x for x in p) for p in r] for r in rings], first):
        # a normal from three corners of which two are 7e-8 apart is not worth much
        c = np.array(r)
        n = np.cross(c, np.roll(c, -1, axis=0)).sum(axis=0)
        ref = max(np.roll(c, -1, axis=0) - c, key=np.linalg.norm)
        surface = plane(g, c[0], n, ref)
        if edges == "corners":
            loop = g.add(POLY_LOOP, struct.pack(f"<i{c.size}d", len(c), *c.ravel()))
        else:
            uses = []
            for p, q in zip(r, turned(r, 1), strict=True):
                shared = edges == "ids" and (q, p) in known
                if not shared:
                    known[p, q] = curve_edge(g, p, q)
                uses.append(use(g, known[q, p], 0) if shared else use(g, known[p, q]))
            loop = edge_loop(g, uses)
        faces.append(face(g, surface, [loop]))
    return faces


@pytest.mark.parametrize("edges", ["corners", "ids", "no ids"])
@pytest.mark.parametrize("turn", range(5))
def test_an_edge_shorter_than_the_tolerance_stays(turn, edges, tmp_path):
    for first in range(7):
        for size in (1.0, 100.0):  # OCC drops edges shorter than 1e-7, whatever the size
            prism = solid(lambda g: cut_prism(g, turn, edges, first, size))  # noqa: B023
            stats, path = through_records(tmp_path, prism)
            assert_complete(stats, 7, {})
            assert_closed(path, 15)
        assert opened(path) == (1, 7, 15, pytest.approx(size**3))


@pytest.mark.parametrize("gap", [0.0, 1e-9, 1e-8])
def test_a_first_corner_given_again_at_the_end_is_no_edge(gap, tmp_path):
    def repeated(g):
        return [polygon_face(g, [*map(tuple, c), (c[0][0] + gap, *c[0][1:])]) for c in UNIT_BOX]

    stats, path = through_records(tmp_path, solid(repeated))
    assert_complete(stats, 6, {})
    assert_closed(path, 12)


def test_an_edge_written_as_a_polyline_is_one_polyline(tmp_path):
    """An arc in the form of a composite curve, which STEP edges get as a polyline."""

    def composite(g, z):
        return g.add(COMPOSITE_CURVE, struct.pack("<iii", 1, circle(g, z), 1))

    source = solid(lambda g: half_cylinder(g, arc=composite))
    stats, path = through_records(tmp_path, source)
    assert path.read_bytes().count(b"=POLYLINE(") == stats["edges_polyline_approx"] == 2
    assert_closed(path, 6)


def test_faces_that_look_different_ways_are_counted(tmp_path):
    pieces = solid(lambda g: box(g, turned=(0, 3)), lambda g: box(g, at=(3, 0, 0), turned=(1,)))
    stats, path = through_records(tmp_path, pieces)
    assert_complete(stats, 12, {"shell:faces-turned-against-each-other": 1})
    assert opened(path) == (2, 12, 24, pytest.approx(2.0))


def test_a_hollow_extrusion_has_shared_edges(tmp_path):
    g = Ngeom()
    profile = g.profile(
        [g.poly_bound([(0, 0), (3, 0), (3, 2), (0, 2)]), g.poly_bound([(1, 0.5), (2, 0.5), (2, 1), (1, 1)])]
    )
    blob = g.blob(g.add(50, struct.pack("<ii4d", profile, g.placement3(), 0, 0, 1, 2.0)))
    _, path = through_records(tmp_path, blob)
    assert_closed(path, 24)
    assert opened(path) == (1, 10, 24, pytest.approx(2 * (6 - 0.5)))


# -- swept sections --------------------------------------------------------------------------------------


def regular(n, r, x=0.0):
    return [(x + r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def section_area(loops):
    outer, *holes = [0.5 * n * r * r * math.sin(2 * math.pi / n) for n, r, _ in loops]
    return outer - sum(holes)


SECTIONS = {  # (corners, radius, x) of each outline, all symmetric about their own x
    "many-sided": [(48, 0.5, 0.0)],
    "hollow": [(12, 0.5, 0.0), (4, 0.2, 0.0)],
    "two holes": [(4, 0.5, 0.0), (4, 0.1, -0.2), (4, 0.1, 0.2)],
}
PATHS = {"straight": 3.0, "arc": 4 * 1.2, "full turn": 4 * 2 * math.pi}  # the lengths; the turns have radius 4


def sweep_record(g, section, path):
    if path == "straight":
        at, x, y = [(0, 0, 0), (0, 0, 1), (0, 0, 3)], [(1, 0, 0)] * 3, [(0, 1, 0)] * 3
    else:
        a = np.linspace(0, PATHS[path] / 4, 49)
        x = np.c_[np.cos(a), np.sin(a), 0 * a]
        at, y = 4 * x, np.tile([0.0, 0, 1], (49, 1))
    return g.sweep(g.profile([g.poly_bound(regular(*loop)) for loop in SECTIONS[section]]), at, x, y)


def assert_swept(path, section, along, scale=1.0):
    corners = sum(n for n, *_ in SECTIONS[section])
    # a full turn is two half turns of every side, and has no ends
    faces, edges = (2 * corners, 4 * corners) if along == "full turn" else (corners + 2, 3 * corners)
    assert_closed(path, edges)
    volume = section_area(SECTIONS[section]) * PATHS[along] * scale
    assert opened(path) == (1, faces, edges, pytest.approx(volume, rel=1e-6))
    assert native_volume(path) == pytest.approx(volume, rel=3e-3)
    holes = len(SECTIONS[section]) - 1 if along == "full turn" else 0
    data = path.read_bytes()
    assert (data.count(b"=BREP_WITH_VOIDS("), data.count(b"=ORIENTED_CLOSED_SHELL(")) == (holes > 0, holes)


@pytest.mark.parametrize("write", [through_records, through_step], ids=["records", "step"])
@pytest.mark.parametrize("along", list(PATHS))
@pytest.mark.parametrize("section", list(SECTIONS))
def test_a_swept_section(section, along, write, tmp_path):
    g = Ngeom()
    stats, path = write(tmp_path, g.blob(sweep_record(g, section, along)))
    assert (stats["solids_out"], stats["drop_reasons"], stats["shell_notes"]) == (1, {}, {})
    assert_swept(path, section, along)


@pytest.mark.parametrize("write", [through_records, through_step], ids=["records", "step"])
@pytest.mark.parametrize("section", list(SECTIONS))
def test_a_mirrored_full_turn(section, write, tmp_path):
    g = Ngeom()
    _, path = write(tmp_path, g.blob(sweep_record(g, section, "full turn")), MIRROR_AND_SCALE)
    assert_swept(path, section, "full turn", scale=8.0)


@pytest.mark.parametrize("write", [through_records, through_step], ids=["records", "step"])
@pytest.mark.parametrize("along", ["straight", "full turn"])
@pytest.mark.parametrize("section", list(SECTIONS))
def test_a_swept_operand_of_a_boolean(section, along, write, tmp_path):
    """With a cube apart from it. OCC reads no BOOLEAN_RESULT, so the volume is the native reader's."""
    g = Ngeom()
    cube = shell(g, box(g, (20, 0, 0)))
    root = g.add(BOOLEAN_RESULT, struct.pack("<iii", 1, sweep_record(g, section, along), cube))
    stats, path = write(tmp_path, g.blob(root))
    assert (stats["solids_out"], stats["drop_reasons"], stats["shell_notes"]) == (1, {}, {})
    corners = sum(n for n, *_ in SECTIONS[section])
    assert_closed(path, (4 if along == "full turn" else 3) * corners + 12)
    volume = section_area(SECTIONS[section]) * PATHS[along] + 1
    assert native_volume(path) == pytest.approx(volume, rel=3e-3)


def test_the_section_of_a_hollow_extrusion_under_a_shear(tmp_path):
    """A placement that no EXTRUDED_AREA_SOLID has: written face by face."""
    g = Ngeom()
    profile = g.profile([g.poly_bound(regular(12, 0.5)), g.poly_bound(regular(4, 0.2))])
    blob = g.blob(g.add(50, struct.pack("<ii4d", profile, g.placement3(), 0, 0, 1, 2.0)))
    _, path = through_records(tmp_path, blob, [[1.0, 0.3, 0, 0], [0, 1, 0.2, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert_closed(path, 48)
    assert opened(path) == (1, 18, 48, pytest.approx(2 * section_area(SECTIONS["hollow"])))


# -- whole surfaces --------------------------------------------------------------------------------------


@pytest.mark.parametrize("write", [through_records, through_step], ids=["records", "step"])
@pytest.mark.parametrize("placement", [None, MIRROR])
@pytest.mark.parametrize("kind", ["sphere", "torus", "spline"])
def test_a_face_that_is_a_whole_surface(kind, placement, write, tmp_path):
    build, volume = {
        "sphere": (lambda g: [ball(g, (1, 2, 3), 2.0)], 4 / 3 * math.pi * 8),
        "torus": (lambda g: [torus(g)], 2 * math.pi**2 * 4),
        "spline": (lambda g: [closed_spline(g)], 39.669968),
    }[kind]
    stats, path = write(tmp_path, solid(build), *([placement] if placement else []))
    assert (stats["faces_out"], stats["faces_dropped"], stats["drop_reasons"]) == (1, 0, {})
    solids, faces, _, occ_volume = opened(path)
    assert (solids, faces, occ_volume) == (1, 1, pytest.approx(volume, rel=1e-6))
    assert native_volume(path, step=20.0) == pytest.approx(volume, rel=3e-2)


def test_a_plane_without_a_boundary_is_still_dropped(tmp_path):
    stats, _ = through_records(tmp_path, solid(box, lambda g: [face(g, plane(g, (0, 0, 9), (0, 0, 1)))]))
    assert (stats["faces_out"], stats["drop_reasons"]) == (6, {"face:no-bounds": 1})


# -- several shells --------------------------------------------------------------------------------------

INNER = {"at": (1, 1, 1), "size": 1.0}
SHELLS = {  # solids, voids, faces, volume, whether the inner faces look into the cavity
    "cavity": ([lambda g: box(g, size=3.0), lambda g: box(g, inwards=True, **INNER)], 1, 1, 12, 26.0),
    "cavity given as a solid": ([lambda g: box(g, size=3.0), lambda g: box(g, **INNER)], 1, 1, 12, 26.0),
    "the cavity first": ([lambda g: box(g, inwards=True, **INNER), lambda g: box(g, size=3.0)], 1, 1, 12, 26.0),
    "two pieces": ([box, lambda g: box(g, at=(3, 0, 0))], 2, 0, 12, 2.0),
    "a solid in a cavity": (
        [lambda g: box(g, (2, 2, 2)), lambda g: box(g, size=5.0), lambda g: box(g, (1, 1, 1), 3.0, inwards=True)],
        2,
        1,
        18,
        125.0 - 27.0 + 1.0,
    ),
    "thin wall": ([lambda g: [ball(g, r=10.0)], lambda g: [ball(g, (0.02, 0, 0), 9.95, 0)]], 1, 1, 2, None),
    "ball in a torus": ([lambda g: [torus(g)], lambda g: [ball(g, (4, 0, 0), 0.5)]], 1, 1, 2, None),
    "ball in the hole of a torus": ([lambda g: [torus(g)], lambda g: [ball(g, r=0.5)]], 2, 0, 2, None),
    "ball in a half cylinder": ([half_cylinder, lambda g: [ball(g, (0, 0.3, 1), 0.2)]], 1, 1, 5, None),
    "ball beside it, in its box": (
        [half_cylinder, lambda g: [ball(g, (0.75, 0.9, 1), 0.05)]],
        2,
        0,
        5,
        math.pi + 4 / 3 * math.pi * 0.05**3,
    ),
}
BALL = 4 / 3 * math.pi
SHELL_VOLUMES = {
    "thin wall": BALL * (10.0**3 - 9.95**3),
    "ball in a torus": 8 * math.pi**2 - BALL * 0.5**3,
    "ball in the hole of a torus": 8 * math.pi**2 + BALL * 0.5**3,
    "ball in a half cylinder": math.pi - BALL * 0.2**3,
}


@pytest.mark.parametrize("write", [through_records, through_step], ids=["records", "step"])
@pytest.mark.parametrize("kind", list(SHELLS))
def test_cavities_and_pieces(kind, write, tmp_path):
    parts, solids, voids, faces, volume = SHELLS[kind]
    stats, path = write(tmp_path, solid(*parts))
    assert stats["drop_reasons"] == {}
    data = path.read_bytes()
    assert data.count(b"=BREP_WITH_VOIDS(") == (voids > 0) and data.count(b"=ORIENTED_CLOSED_SHELL(") == voids
    found = opened(path)
    assert (found[0], found[1]) == (solids, faces)
    assert found[3] == pytest.approx(volume or SHELL_VOLUMES[kind], rel=1e-6)
    assert all(sorted(u) == [False, True] for u in edge_uses(path))


def ball_with_a_seam(g, outwards):
    """A whole sphere as many files have it: its only edge goes from pole to pole, and its loop up and down again."""
    centre = (1.5, 1.5, 1.5)
    meridian = g.add(CIRCLE, struct.pack("<id", g.placement3(centre, (0, -1, 0)), 1.0))
    seam = curve_edge(g, (1.5, 1.5, 0.5), (1.5, 1.5, 2.5), meridian)
    surface = g.add(SPHERE, struct.pack("<id", g.placement3(centre), 1.0))
    return [face(g, surface, [edge_loop(g, [use(g, seam), use(g, seam, 0)])], outwards)]


@pytest.mark.parametrize("write", [through_records, through_step], ids=["records", "step"])
@pytest.mark.parametrize("outwards", [1, 0], ids=["outwards", "inwards"])
def test_a_ball_with_a_seam_is_a_cavity(outwards, write, tmp_path):
    """Its faces looking inwards, the ball was a solid of its own, which filled the cavity."""
    _, path = write(tmp_path, solid(lambda g: box(g, size=3.0), lambda g: ball_with_a_seam(g, outwards)))
    assert path.read_text().count("=BREP_WITH_VOIDS(") == 1
    solids, faces, _, volume = opened(path)
    assert (solids, faces, volume) == (1, 7, pytest.approx(27 - BALL, rel=1e-6))


def through_one_shell(tmp_path, blob):
    """STEP to STEP, from a source whose only shell has the faces of all shells."""
    _, first = through_records(tmp_path, blob)
    text = first.read_text()
    faces = ",".join(re.findall(r"=CLOSED_SHELL\('',\((.*)\)\);", text))
    breps = re.findall(r"^#(\d+)=(?:MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS)\(.*\n", text, re.MULTILINE)
    text = re.sub(
        r"^#\d+=(ORIENTED_CLOSED_SHELL|MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS)\(.*\n", "", text, flags=re.MULTILINE
    )
    text = re.sub(
        r"^(#\d+=ADVANCED_BREP_SHAPE_REPRESENTATION\('[^']*',\()[^)]*", rf"\g<1>#{breps[0]}", text, flags=re.MULTILINE
    )
    brep = f"#900000=CLOSED_SHELL('',({faces}));\n#{breps[0]}=MANIFOLD_SOLID_BREP('',#900000);\n"
    source, out = tmp_path / "one_shell.stp", tmp_path / "step.stp"
    source.write_text(text.replace("ENDSEC;\nEND-ISO", brep + "ENDSEC;\nEND-ISO"))
    return cad.stream_step_to_step(str(source), str(out)), out


FRAME = {"z0": 0, "z1": 2, "outline": square(0, 10), "holes": [square(1, 9)]}  # 72
# round the same hollow, open at one side, and higher than its arms are long: 336
AROUND = {"z0": 0, "z1": 12, "outline": [(10, 10), (9, 10), (9, 1), (1, 1), (1, 10), (0, 10), (0, 0), (10, 0)]}
POST = {"z0": -2, "z1": -1, "outline": square(-1, 11), "post": (square(2, 8), 3)}  # 288, through the hollow
HIGH_POST = {**POST, "post": (square(2, 8), 13)}  # 648
HOLLOWS = {  # the shells, their volumes by what they are: solids, voids
    "frame round a post": ([FRAME, POST], [72, 288], []),
    "open frame round a post": ([AROUND, HIGH_POST], [336, 648], []),
    "a cavity like a frame": ([{"z0": -3, "z1": 5, "outline": square(-2, 12)}, FRAME], [1568], [72]),
    "a cavity like an open frame": ([{"z0": -3, "z1": 15, "outline": square(-2, 12)}, AROUND], [3528], [336]),
    "a cavity in a frame": ([FRAME, {"z0": 0.5, "z1": 1.5, "outline": square(0.25, 0.75)}], [72], [0.25]),
    "a frame in a cavity": (
        [{"z0": -5, "z1": 7, "outline": square(-4, 14)}, {"z0": -3, "z1": 5, "outline": square(-2, 12)}, FRAME],
        [3888, 72],
        [1568],
    ),
    "a frame round a post in a cavity": (
        [{"z0": -5, "z1": 7, "outline": square(-4, 14)}, {"z0": -3, "z1": 5, "outline": square(-2, 12)}, FRAME, POST],
        [3888, 72, 288],
        [1568],
    ),
}


@pytest.mark.parametrize("write", [through_records, through_step, through_one_shell], ids=["records", "step", "joined"])
@pytest.mark.parametrize("backwards", [False, True], ids=["", "the other order"])
@pytest.mark.parametrize("kind", list(HOLLOWS))
def test_shells_with_a_hollow(kind, backwards, write, tmp_path):
    """OCC opens a solid beside another one as a solid even if the file calls it a void, so the file is looked at."""
    shapes, solids, voids = HOLLOWS[kind]
    parts = [lambda g, shape=shape: upright(g, **shape) for shape in shapes]
    stats, path = write(tmp_path, solid(*(parts[::-1] if backwards else parts)))
    assert (stats["drop_reasons"], stats["shell_notes"]) == ({}, {})
    data = path.read_bytes()
    count = [data.count(b"=" + kind + b"(") for kind in (b"MANIFOLD_SOLID_BREP", b"BREP_WITH_VOIDS")]
    assert count == [len(solids) - len(voids), len(voids)]
    outer, inner = shell_volumes(path)
    assert outer == pytest.approx(sorted(solids))
    assert inner == pytest.approx(sorted(-v for v in voids))  # looking into the cavity, by the faces or by the flag
    assert opened(path)[0] == len(solids)
    assert opened(path)[3] == pytest.approx(sum(solids) - sum(voids))


@pytest.mark.parametrize("about_x, about_z", [(70, 85), (80, 0), (80, 10)])
def test_a_cavity_level_with_a_face_round_a_post(about_x, about_z, tmp_path):
    """The middle of the cavity is in the plane of that face, inside the face's hole. Turned, so that the points are
    off that plane by rounding errors, to either side."""
    a, b = np.radians([about_x, about_z])
    turn = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    turn = turn @ [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    stepped = {"z0": -4, "z1": 1, "outline": square(-2, 12), "post": (square(-1, 11), 4)}
    parts = [lambda g, shape=shape: upright(g, **shape, turn=turn) for shape in (stepped, FRAME)]
    _, path = through_records(tmp_path, solid(*parts))
    data = path.read_bytes()
    assert (data.count(b"=MANIFOLD_SOLID_BREP("), data.count(b"=BREP_WITH_VOIDS(")) == (0, 1)
    outer, inner = shell_volumes(path)
    assert (outer, inner) == (pytest.approx([980 + 432]), pytest.approx([-72]))
    assert opened(path)[0] == 1


@pytest.mark.parametrize("placement", [MIRROR, MIRROR_AND_SCALE], ids=["mirror", "mirror and scale"])
def test_a_placed_cavity(placement, tmp_path):
    parts, *_, volume = SHELLS["cavity"]
    _, path = through_records(tmp_path, solid(*parts), placement)
    volume *= abs(np.linalg.det(np.array(placement)[:3, :3]))
    assert opened(path) == (1, 12, 24, pytest.approx(volume))
    assert native_volume(path) == pytest.approx(volume, rel=1e-5)


def test_the_pieces_of_a_coloured_solid(tmp_path):
    """Each piece is a brep of its own, and has the colour and the name."""
    path = tmp_path / "coloured.stp"
    blob = solid(*SHELLS["two pieces"][0])
    assert cad.stream_ngeom_to_step([("solid", blob, (1.0, 0.0, 0.0, 1.0))], str(path))["solids_out"] == 1
    text = path.read_text()
    breps = re.findall(r"#(\d+)=MANIFOLD_SOLID_BREP\('solid'", text)
    assert len(breps) == 2
    assert sorted(re.findall(r"=STYLED_ITEM\('color',\(#\d+\),#(\d+)\)", text)) == sorted(breps)
    whole, *pieces = cad.read_step_shapes(path.read_bytes())  # the part, then what has a colour of its own in it
    assert (whole.name, len(cad.solids(whole.shape))) == ("solid", 2)
    assert [(tuple(p.color), len(cad.solids(p.shape))) for p in pieces] == [((1.0, 0.0, 0.0), 1)] * 2


def test_brep_operands_of_a_boolean(tmp_path):
    """One operand of two pieces, the other of one."""
    g = Ngeom()
    body = shell(g, box(g, size=3.0))
    cutters = shell(g, box(g, (-0.5, -0.5, 2.5)) + box(g, (2.5, 2.5, 2.5)))
    stats, path = through_records(tmp_path, g.blob(g.add(BOOLEAN_RESULT, struct.pack("<iii", 0, body, cutters))))
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    text = path.read_text()
    assert_closed(path, 36)
    assert (text.count("=MANIFOLD_SOLID_BREP("), text.count(",.UNION.,"), text.count(",.DIFFERENCE.,")) == (3, 1, 1)
    assert native_volume(path) == pytest.approx(27 - 2 * 0.5**3, rel=1e-5)


@pytest.mark.parametrize("nested", [False, True], ids=["", "in a boolean"])
@pytest.mark.parametrize("operand", [0, 1])
@pytest.mark.parametrize("inwards", [True, False], ids=["T", "F"])
def test_an_operand_with_a_cavity(inwards, operand, nested, tmp_path):
    """A void given as .F., its faces outwards, is not read: it would add its volume to the operand's."""
    g = Ngeom()
    hollow = shell(g, box(g, size=3.0) + box(g, inwards=inwards, **INNER))
    if nested:
        hollow = g.add(BOOLEAN_RESULT, struct.pack("<iii", 1, hollow, shell(g, box(g, (20, 0, 0)))))
    operands = [hollow, shell(g, box(g, (10, 0, 0)))]
    root = g.add(BOOLEAN_RESULT, struct.pack("<iii", 1, *(operands[::-1] if operand else operands)))
    _, source = through_records(tmp_path, g.blob(root))
    flags = re.findall(r"=ORIENTED_CLOSED_SHELL\('',\*,#\d+,\.([TF])\.\)", source.read_text())
    assert flags == ["T" if inwards else "F"]
    out = tmp_path / "out"
    for convert in (cad.stream_step_to_step, cad.stream_step_to_ifc):
        stats = convert(str(source), str(out))
        assert (stats["solids_in"], stats["solids_out"]) == (1, int(inwards))
        assert stats["drop_reasons"] == ({} if inwards else {"root:no-geometry": 1})
        if inwards and convert is cad.stream_step_to_step:
            assert native_volume(out) == pytest.approx(27 + nested, rel=1e-5)


# -- what does not close ---------------------------------------------------------------------------------


@every_writer
def test_a_single_face_is_complete(write, tmp_path):
    stats, path = write(tmp_path, solid(lambda g: box(g)[:1]))
    assert_complete(stats, 1, {"shell:open": 1})
    assert opened(path)[:2] == (0, 1)


@pytest.mark.parametrize("threads", [1, 3])
def test_notes_are_summed_over_solids_and_threads(threads, tmp_path):
    source, out = tmp_path / "source.stp", tmp_path / "out.stp"
    open_box, boxes_on_an_edge = solid(lambda g: box(g)[:5]), solid(box, lambda g: box(g, at=(1, 1, 0)))
    blobs = [open_box] * 7 + [boxes_on_an_edge] * 4 + [solid(box)] * 5
    notes = {"shell:open": 7, "shell:edge-of-more-than-two-faces": 4}
    first = cad.stream_ngeom_to_step([(f"solid{i}", b) for i, b in enumerate(blobs)], str(source))
    second = cad.stream_step_to_step(str(source), str(out), num_threads=threads)
    parity = cad.step_parity(str(source), num_threads=threads)
    for stats in (first, second, parity["step"]):
        assert (stats["drop_reasons"], stats["shell_notes"], stats["faces_dropped"]) == ({}, notes, 0)
    assert parity["ifc"]["drop_reasons"] == {}


@pytest.mark.parametrize("open_first", [True, False])
def test_a_boolean_that_is_not_written_has_a_reason_and_no_note(open_first, tmp_path):
    """One operand is an open shell, which is written; the other has no face that can be."""
    g = Ngeom()
    operands = [shell(g, box(g)[:5]), shell(g, [face(g, plane(g, (0, 0, 0), (0, 0, 1)))])]
    root = g.add(BOOLEAN_RESULT, struct.pack("<iii", 0, *(operands if open_first else operands[::-1])))
    stats, _ = through_records(tmp_path, g.blob(root))
    assert (stats["solids_out"], stats["solids_skipped"]) == (0, 1)
    assert (stats["drop_reasons"], stats["shell_notes"]) == ({"face:no-bounds": 1}, {})


def test_an_open_operand_is_noted(tmp_path):
    g = Ngeom()
    root = g.add(BOOLEAN_RESULT, struct.pack("<iii", 0, shell(g, box(g)[:5]), shell(g, box(g, (0.5, 0.5, 0.5)))))
    stats, _ = through_records(tmp_path, g.blob(root))
    assert_complete(stats, 11, {"shell:open": 1})


@every_writer
def test_an_open_shell_is_written_and_counted(write, tmp_path):
    stats, path = write(tmp_path, solid(lambda g: box(g)[:5]))
    assert_complete(stats, 5, {"shell:open": 1})
    assert opened(path)[1] == 5
    assert len(edge_uses(path)) == 12


def test_a_closed_shell_beside_an_open_one_is_a_solid(tmp_path):
    stats, path = through_records(tmp_path, solid(box, lambda g: box(g, at=(3, 0, 0))[:5]))
    assert_complete(stats, 11, {"shell:open": 1})
    solids, faces, *_ = opened(path)
    assert (solids, faces) == (1, 11)


def test_an_edge_of_four_faces_is_written_and_counted(tmp_path):
    """Two boxes that touch along an edge, which corner lists don't tell apart."""
    stats, path = through_records(tmp_path, solid(box, lambda g: box(g, at=(1, 1, 0))))
    assert_complete(stats, 12, {"shell:edge-of-more-than-two-faces": 1})
    assert sorted(len(u) for u in edge_uses(path)) == [2] * 22 + [4]
    assert opened(path)[1] == 12


def test_boxes_that_touch_with_edges_of_their_own_are_two_solids(tmp_path):
    parts = [lambda g: box(g, edges="ids"), lambda g: box(g, at=(1, 1, 0), edges="ids")]
    stats, path = through_records(tmp_path, solid(*parts))
    assert stats["drop_reasons"] == {}
    assert_closed(path, 24)
    assert opened(path) == (2, 12, 24, pytest.approx(2.0))
