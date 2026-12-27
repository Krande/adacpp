"""Cavities in the form of a ring, whatever faces the ring is made of.

A ring can be one face, whose outline then runs along a seam and back again both ways round. Such a seam bounds
nothing, but the search for nested shells took it for two boundaries at one place, in an order that came from rounding,
and so the face for nothing, or for all of the ring twice. The cavity was then written as a solid of its own, which
fills it, and nothing said so.
"""

import math
import struct
from itertools import product

import numpy as np
import pytest
from ngeom_blob import CIRCLE, FACE_SURFACE
from test_step_shared_edges import (
    BSPLINE_SURFACE,
    CYLINDER,
    MIRROR,
    TORUS,
    ball,
    box,
    curve_edge,
    edge_loop,
    face,
    opened,
    plane,
    solid,
    through_records,
    through_step,
    use,
)

LINEAR_EXTRUSION, REVOLUTION = 46, 47
SIZE, CENTRE, MAJOR = 12.0, np.array([6.0, 6.0, 6.0]), 3.0


def circle(g, at, normal, ref, r):
    return g.add(CIRCLE, struct.pack("<id", g.placement3(at, normal, ref), r))


def torus_surface(g, r):
    return g.add(TORUS, struct.pack("<idd", g.placement3(CENTRE), MAJOR, r))


def revolved_circle(g, r):
    tube = circle(g, CENTRE + (MAJOR, 0, 0), (0, -1, 0), (1, 0, 0), r)
    return g.add(REVOLUTION, struct.pack("<iii", tube, g.placement3(CENTRE), -1))


def spline(closed):
    """The ring exactly, as a rational spline of nine by nine points."""

    def surface(g, r):
        square = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)]
        points, weights = [], []
        for (i, (x, y)), (j, (a, b)) in product(enumerate(square), enumerate(square)):
            points += [*(CENTRE + ((MAJOR + a * r) * x, (MAJOR + a * r) * y, b * r))]
            weights.append(math.sqrt(0.5) ** (i % 2 + j % 2))
        knots = struct.pack("<i5d5i", 5, *range(5), 3, 2, 2, 2, 3)
        head = struct.pack("<7i", 2, 2, closed, closed, 0, 9, 9)
        return g.add(
            BSPLINE_SURFACE, head + struct.pack("<243d", *points) + 2 * knots + struct.pack("<i81d", 1, *weights)
        )

    return surface


SURFACES = {
    "torus": torus_surface,
    "revolution": revolved_circle,
    "spline": spline(1),
    "spline not said to be closed": spline(0),
}


def ring(g, r, pieces=(1, 1), seam=(0.0, 0.0), outwards=1, surface=torus_surface, start=0):
    """`pieces`: how many faces there are round the axis and round the tube. `seam`: the angles where the first one
    begins. `start`: the edge that the loops begin with."""
    n, m = pieces
    around = [seam[0] + 2 * math.pi * i / n for i in range(n)]
    tube = [seam[1] + 2 * math.pi * j / m for j in range(m)]
    out = [np.array([math.cos(a), math.sin(a), 0.0]) for a in around]
    up = np.array([0.0, 0.0, 1.0])
    corner = lambda i, j: tuple(CENTRE + (MAJOR + r * math.cos(tube[j])) * out[i] + r * math.sin(tube[j]) * up)
    along, across = {}, {}
    for i, j in product(range(n), range(m)):
        level = circle(g, CENTRE + r * math.sin(tube[j]) * up, up, out[i], MAJOR + r * math.cos(tube[j]))
        along[i, j] = curve_edge(g, corner(i, j), corner((i + 1) % n, j), level)
        section = circle(g, CENTRE + MAJOR * out[i], np.cross(out[i], up), out[i], r)
        across[i, j] = curve_edge(g, corner(i, j), corner(i, (j + 1) % m), section)
    faces, on = [], surface(g, r)
    for i, j in product(range(n), range(m)):
        loop = [(along[i, j], 1), (across[(i + 1) % n, j], 1), (along[i, (j + 1) % m], 0), (across[i, j], 0)]
        if not outwards:
            loop = [(e, 1 - way) for e, way in reversed(loop)]
        loop = loop[start:] + loop[:start]
        faces.append(face(g, on, [edge_loop(g, [use(g, *u) for u in loop])], outwards))
    return faces


def whole(g, r, outwards=1):
    return [face(g, torus_surface(g, r), outwards=outwards)]


def ring_volume(r):
    return 2 * math.pi**2 * MAJOR * r**2


def check(write, tmp_path, cavities, faces, volume, *placements, rel=1e-6):
    stats, path = write(tmp_path, solid(lambda g: box(g, size=SIZE), *cavities), *placements)
    assert (stats["drop_reasons"], stats["shell_notes"]) == ({}, {})
    text = path.read_text()
    assert (text.count("=BREP_WITH_VOIDS("), text.count("=MANIFOLD_SOLID_BREP(")) == (1, 0)
    assert text.count("=ORIENTED_CLOSED_SHELL(") == len(cavities)
    solids, found, _, left = opened(path)
    assert (solids, found) == (1, 6 + faces)
    assert SIZE**3 - left == pytest.approx(volume, rel=rel)


writers = pytest.mark.parametrize("write", [through_records, through_step], ids=["records", "step"])
sides = pytest.mark.parametrize("outwards", [1, 0], ids=["outwards", "inwards"])
radii = pytest.mark.parametrize("r", [1.0, 0.05])
SEAMS = {"outside": 0.0, "off": 0.3, "top": math.pi / 2, "inside": math.pi, "bottom": -math.pi / 2}
PIECES = {
    "one face": (1, 1),
    "halves round the axis": (2, 1),
    "halves round the tube": (1, 2),
    "2x2": (2, 2),
    "3x3": (3, 3),
}


@writers
@sides
@radii
@pytest.mark.parametrize("seam", SEAMS)
@pytest.mark.parametrize("pieces", PIECES)
def test_a_ring(pieces, seam, r, outwards, write, tmp_path):
    n, m = PIECES[pieces]
    cavity = lambda g: ring(g, r, (n, m), (0.7, SEAMS[seam]), outwards)
    check(write, tmp_path, [cavity], n * m, ring_volume(r))


@sides
@pytest.mark.parametrize("start", range(4))
@pytest.mark.parametrize("round_axis", SEAMS)
@pytest.mark.parametrize("round_tube", SEAMS)
def test_the_place_of_the_seams(round_axis, round_tube, start, outwards, tmp_path):
    cavity = lambda g: ring(g, 1.0, (1, 1), (SEAMS[round_axis], SEAMS[round_tube]), outwards, start=start)
    check(through_records, tmp_path, [cavity], 1, ring_volume(1.0))


@writers
@sides
@radii
def test_a_ring_without_a_boundary(r, outwards, write, tmp_path):
    check(write, tmp_path, [lambda g: whole(g, r, outwards)], 1, ring_volume(r))


@writers
@sides
@radii
@pytest.mark.parametrize("pieces", PIECES)
@pytest.mark.parametrize("surface", [s for s in SURFACES if s != "torus"])
def test_other_surfaces_that_close_on_themselves(surface, pieces, r, outwards, write, tmp_path):
    n, m = PIECES[pieces]
    cavity = lambda g: ring(g, r, (n, m), outwards=outwards, surface=SURFACES[surface])
    # OCC integrates a rational spline only roughly: the ring's own volume comes out up to 1.2 % off
    check(write, tmp_path, [cavity], n * m, ring_volume(r), rel=0.02 if "spline" in surface else 1e-6)


@sides
@radii
@pytest.mark.parametrize("pieces", PIECES)
def test_mirrored(pieces, r, outwards, tmp_path):
    n, m = PIECES[pieces]
    cavity = lambda g: ring(g, r, (n, m), outwards=outwards)
    check(through_records, tmp_path, [cavity], n * m, ring_volume(r), MIRROR)


def cylinder(g, outwards):
    """Radius 0.5, 2 high, with a seam."""
    ends = [(6.5, 6.0, z) for z in (5.0, 7.0)]
    rims = [curve_edge(g, p, p, circle(g, (6, 6, p[2]), (0, 0, 1), (1, 0, 0), 0.5)) for p in ends]
    seam = curve_edge(g, *ends)
    way = lambda loop: loop if outwards else [(e, 1 - w) for e, w in reversed(loop)]
    loop = lambda *uses: [edge_loop(g, [use(g, *u) for u in way(list(uses))])]
    side = g.add(CYLINDER, struct.pack("<id", g.placement3((6, 6, 5)), 0.5))
    up = 1 if outwards else -1
    return [
        face(g, side, loop((rims[0], 1), (seam, 1), (rims[1], 0), (seam, 0)), outwards),
        face(g, plane(g, ends[0], (0, 0, -up)), loop((rims[0], 0))),
        face(g, plane(g, ends[1], (0, 0, up)), loop((rims[1], 1))),
    ]


@writers
@sides
@pytest.mark.parametrize("second", ["cylinder", "ball", "box"])
def test_a_second_cavity_beside_it(second, outwards, write, tmp_path):
    """All of them within the hole of the ring, whose box is around theirs."""
    build, faces, volume = {
        "cylinder": (lambda g: cylinder(g, outwards), 3, math.pi / 2),
        "ball": (lambda g: [ball(g, CENTRE, 0.5, outwards)], 1, math.pi / 6),
        "box": (lambda g: box(g, CENTRE - 0.5, 1.0, inwards=not outwards), 6, 1.0),
    }[second]
    cavities = [lambda g: ring(g, 1.0, outwards=outwards), build]
    check(write, tmp_path, cavities, 1 + faces, ring_volume(1.0) + volume)


def test_a_ring_within_the_material_of_a_ring(tmp_path):
    """A ring-shaped solid with a ring-shaped cavity, and a ball in the hole, which is a piece of its own."""
    pieces = solid(lambda g: ring(g, 1.0), lambda g: ring(g, 0.25), lambda g: [ball(g, CENTRE, 0.5)])
    stats, path = through_records(tmp_path, pieces)
    assert stats["shell_notes"] == {}
    volume = ring_volume(1.0) - ring_volume(0.25) + math.pi / 6
    assert opened(path)[::3] == (2, pytest.approx(volume, rel=1e-6))


@pytest.mark.parametrize("beside", [False, True], ids=["inside", "beside"])
def test_faces_that_do_not_tell_are_counted(beside, tmp_path):
    """A face on a surface far away from its edges: what its shell encloses can't be told. That only matters if
    there is another shell around it."""

    def cavity(g):
        faces = box(g, (20.0, 5, 5) if beside else (5, 5, 5), 1.0)
        record, profile = g.recs[faces[0]], circle(g, (500, 500, 0), (0, 0, 1), (1, 0, 0), 1.0)
        wrong = g.add(LINEAR_EXTRUSION, struct.pack("<ii4d", profile, -1, 0, 0, 1, 1.0))
        faces[0] = g.add(FACE_SURFACE, struct.pack("<i", wrong) + record[12:])
        return faces

    stats, _ = through_records(tmp_path, solid(lambda g: box(g, size=SIZE), cavity))
    assert stats["shell_notes"] == ({} if beside else {"shell:nesting-unknown": 1})
    assert (stats["drop_reasons"], stats["faces_dropped"]) == ({}, 0)
