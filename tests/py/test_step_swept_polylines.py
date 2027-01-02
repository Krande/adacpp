"""Faces of a STEP file on a surface swept from a POLYLINE: a prism and a quarter turn, each with a folded side."""

import math

import pytest
from test_step_cavities import refs
from test_step_edge_curves import Cone, file, in_occ, measured, triangles

from adacpp import cad


def edge(m, a, b, curve=None):
    return m.add(f"EDGE_CURVE('',#{a[1]},#{b[1]},#{curve or m.line(a[0], b[0])},.T.)")


def corner(m, *p):
    return p, m.add(f"VERTEX_POINT('',#{m.at(p)})")


def solid(m, faces):
    return m.add(f"MANIFOLD_SOLID_BREP('',#{m.add(f'CLOSED_SHELL({chr(39) * 2},{refs(faces)})')})")


def face(m, surface, *edges):
    return m.add(f"ADVANCED_FACE('',(#{m.loop(*edges)}),#{surface},.T.)")


def plane(m, at, normal, along):
    return m.add(f"PLANE('',#{m.place(at, normal, along)})")


def prism(m, fold):
    """Of height 3 on (0, 0), (2, 0), (2, 1), fold, (0, 1); the fold's two sides are one face."""
    outline = [(0, 0), (2, 0), (2, 1), (0, 1)]
    low, high = ([corner(m, *p, z) for p in outline] for z in (0.0, 3.0))
    folded = [(2, 1), *fold, (0, 1)]
    rings = []
    for z, ring in ((0.0, low), (3.0, high)):
        line = m.polyline([(*p, z) for p in folded])
        rings.append(
            [edge(m, a, b, line if k == 2 else None) for k, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1]))]
        )
    up = [edge(m, a, b) for a, b in zip(low, high)]
    surfaces = [
        plane(m, (0, 0, 0), (0, -1, 0), (1, 0, 0)),
        plane(m, (2, 0, 0), (1, 0, 0), (0, 1, 0)),
        m.add(
            f"SURFACE_OF_LINEAR_EXTRUSION('',#{m.polyline([(*p, 0.0) for p in folded])},"
            f"#{m.add(f'VECTOR({chr(39) * 2},#{m.way((0, 0, 1))},3.)')})"
        ),
        plane(m, (0, 0, 0), (-1, 0, 0), (0, 1, 0)),
    ]
    sides = [
        face(m, s, (rings[0][k], True), (up[(k + 1) % 4], True), (rings[1][k], False), (up[k], False))
        for k, s in enumerate(surfaces)
    ]
    ends = [
        face(m, plane(m, (0, 0, 0), (0, 0, -1), (1, 0, 0)), *[(e, False) for e in reversed(rings[0])]),
        face(m, plane(m, (0, 0, 3), (0, 0, 1), (1, 0, 0)), *[(e, True) for e in rings[1]]),
    ]
    return solid(m, [*sides, *ends])


def quarter(m, middle):
    """A quarter turn about z of the area between the axis and (1, 0), (middle, 1), (1, 2)."""
    points = [(1, 0), (middle, 1), (1, 2)] if middle else [(1, 0), (1, 2)]
    lines = [m.polyline([(r * c, r * s, z) for r, z in points]) for c, s in ((1, 0), (0, 1))]
    o, t = corner(m, 0, 0, 0), corner(m, 0, 0, 2)
    (a0, a1), (b0, b1) = ([corner(m, c, s, z) for z in (0, 2)] for c, s in ((1, 0), (0, 1)))
    pa, pb = edge(m, a0, a1, lines[0]), edge(m, b0, b1, lines[1])
    arcs = [
        edge(m, a, b, m.add(f"CIRCLE('',#{m.place((0, 0, z), (0, 0, 1), (1, 0, 0))},1.)"))
        for z, a, b in ((0, a0, b0), (2, a1, b1))
    ]
    axis = edge(m, o, t)
    oa, ob, ta, tb = edge(m, o, a0), edge(m, o, b0), edge(m, t, a1), edge(m, t, b1)
    turned = m.add(
        f"SURFACE_OF_REVOLUTION('',#{lines[0]},#{m.add(f'AXIS1_PLACEMENT({chr(39) * 2},#{m.at((0, 0, 0))},#{m.way((0, 0, 1))})')})"
    )
    return solid(
        m,
        [
            # the normal of a turned curve that goes up, about an axis that goes up, is away from the axis
            face(m, turned, (arcs[0], True), (pb, True), (arcs[1], False), (pa, False)),
            face(m, plane(m, (0, 0, 0), (0, -1, 0), (1, 0, 0)), (oa, True), (pa, True), (ta, False), (axis, False)),
            face(m, plane(m, (0, 0, 0), (-1, 0, 0), (0, 1, 0)), (axis, True), (tb, True), (pb, False), (ob, False)),
            face(m, plane(m, (0, 0, 0), (0, 0, -1), (1, 0, 0)), (ob, True), (arcs[0], False), (oa, False)),
            face(m, plane(m, (0, 0, 2), (0, 0, 1), (1, 0, 0)), (ta, True), (arcs[1], True), (tb, False)),
        ],
    )


def turned_by(middle):
    """The volume and the area of a quarter."""
    r = middle or 1
    volume = 2 * math.pi / 3 * (1 + r + r * r) / 4
    half = (1 + r) / 2  # of one plane side, from z = 0 to 1
    return volume, 2 * math.pi * (1 + r) * math.hypot(1, r - 1) / 4 + 4 * half + math.pi / 2


FOLD = 2 * math.hypot(1, 0.5)
CASES = {
    "extruded, flat": (prism, [], (6.0, 22.0)),
    "extruded, folded": (prism, [(1, 1.5)], (7.5, 2 * 2.5 + 3 * (4 + FOLD))),
    "turned, straight": (quarter, None, turned_by(None)),
    "turned, folded": (quarter, 1.5, turned_by(1.5)),
}


@pytest.mark.parametrize("case", CASES)
def test_a_side_swept_from_a_polyline(case, tmp_path):
    make, form, (volume, area) = CASES[case]
    m = Cone()
    src = file(m, make(m, form), tmp_path)
    step, ifc, back = tmp_path / "out.stp", tmp_path / "out.ifc", tmp_path / "back.stp"
    for stats in (
        cad.stream_step_to_step(str(src), str(step)),
        cad.stream_step_to_ifc(str(src), str(ifc)),
        cad.stream_ifc_to_step(str(ifc), str(back)),
    ):
        assert (stats["drop_reasons"], stats["edges_straightened"]) == ({}, {})
    for path in (src, step, back):
        for closed in (False, True):
            found = measured(triangles(path, closed=closed))
            assert found[:2] == pytest.approx((volume, area), rel=2e-3)
    for path in (step, back):
        assert in_occ(path) == pytest.approx(volume, rel=1e-3)  # its integral is less exact across a fold
