"""adacpp.geom2d through the Python facade: every verb reaches the core, the facade's input handling,
the canonical result form and its errors.

The known answers themselves (touching, collinear and holed operands, winding, joins, ...) are worked
out by hand in tests/geom2d/test_geom2d.cpp, which CI runs natively and compiled to wasm."""

from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pytest

from adacpp import geom2d as g2


def box(x0, y0, x1, y1):
    return [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]


def as_lists(polys):
    return [[r.tolist() for r in p] for p in polys]


def lists(*polys):
    return [[[list(map(float, v)) for v in r] for r in p] for p in polys]


# ---- booleans -------------------------------------------------------------------------------------


def test_overlapping_squares():
    a, b = box(0, 0, 2, 2), box(1, 1, 3, 3)
    assert as_lists(g2.union(a, b)) == lists([[(0, 0), (2, 0), (2, 1), (3, 1), (3, 3), (1, 3), (1, 2), (0, 2)]])
    assert as_lists(g2.intersection(a, b)) == lists(box(1, 1, 2, 2))
    assert as_lists(g2.difference(a, b)) == lists([[(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]])
    x = g2.xor(a, b)
    assert as_lists(x) == lists(
        [[(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]], [[(1, 2), (2, 2), (2, 1), (3, 1), (3, 3), (1, 3)]]
    )
    assert g2.area(x) == pytest.approx(6)
    assert g2.xor(a, a) == []


def test_results_are_float64_contiguous_arrays():
    (poly,) = g2.union(box(0, 0, 1, 1), box(0.5, 0, 2, 1))
    (ring,) = poly
    assert isinstance(ring, np.ndarray) and ring.dtype == np.float64 and ring.shape == (4, 2)
    assert ring.flags.c_contiguous


def test_input_forms():
    ring = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float32)
    want = lists(box(0, 0, 1, 1))
    assert as_lists(g2.union_all(ring)) == want  # a bare ring
    assert as_lists(g2.union_all([ring])) == want  # one polygon
    assert as_lists(g2.union_all([[ring]])) == want  # a list of polygons
    assert as_lists(g2.union_all(ring.tolist())) == want  # nested lists
    assert g2.union_all([]) == []
    with pytest.raises(ValueError):
        g2.union_all(np.zeros((4, 3)))


def test_precision_snapping_and_slivers():
    a, b = box(0, 0, 1, 1), box(0, 1e-10, 1, 1)
    assert g2.difference(a, b) == []  # the 1e-10 strip is below the default 1e-8 grid
    s = g2.difference(a, b, precision=12)
    assert g2.area(s) == pytest.approx(1e-10, abs=1e-16)
    assert as_lists(g2.union_all(box(0.12345, 0, 0.9996, 1), precision=3)) == lists(box(0.123, 0, 1, 1))
    assert as_lists(g2.union_all(box(140, 0, 360, 260), precision=-2)) == lists(box(100, 0, 400, 300))
    with pytest.raises(ValueError):
        g2.union_all(box(0, 0, 1e11, 1))
    with pytest.raises(ValueError):
        g2.union_all(box(0, 0, 1, 1), precision=g2.MAX_PRECISION + 1)
    assert g2.DEFAULT_PRECISION == 8


# ---- offset ---------------------------------------------------------------------------------------


def test_offset_square_per_join():
    sq, d = box(0, 0, 1, 1), 0.25
    assert as_lists(g2.offset(sq, d, join="miter")) == lists(box(-d, -d, 1 + d, 1 + d))
    assert as_lists(g2.offset(sq, d, join="bevel")) == lists(
        [[(-d, 0), (0, -d), (1, -d), (1 + d, 0), (1 + d, 1), (1, 1 + d), (0, 1 + d), (-d, 1)]]
    )
    sqj = g2.offset(sq, d, join="square")
    assert g2.area(sqj) == pytest.approx(2.25 - 4 * d * d * (3 - 2 * math.sqrt(2)), abs=1e-7)
    c = d * (math.sqrt(2) - 1)
    assert sqj[0][0][:2] == pytest.approx(np.array([(-d, -c), (-c, -d)]), abs=2e-8)
    rnd = g2.offset(sq, d)  # round by default: 16 chords per quarter circle
    assert g2.area(rnd) == pytest.approx(1 + 4 * d + 32 * d * d * math.sin(math.pi / 32), abs=1e-6)
    ring = rnd[0][0]
    dist = np.hypot(np.clip(-ring[:, 0], 0, None) + np.clip(ring[:, 0] - 1, 0, None),
                    np.clip(-ring[:, 1], 0, None) + np.clip(ring[:, 1] - 1, 0, None))  # fmt: skip
    assert dist == pytest.approx(np.full(len(ring), d), abs=2e-8)
    assert len(g2.offset(sq, d, arc_tolerance=0.01)[0][0]) < len(ring)
    assert g2.offset(sq, -0.6) == []
    with pytest.raises(ValueError):
        g2.offset(sq, 1.0, join="pointy")


def test_offset_is_of_the_region_the_polygons_cover():
    inner = lists(box(0.1, 0.1, 1.9, 0.9))
    touching = [box(0, 0, 1, 1), box(1, 0, 2, 1)]
    overlapping = [box(0, 0, 1.1, 1), box(1, 0, 2, 1)]
    separate = [box(0, 0, 1, 1), box(1.5, 0, 2.5, 1)]

    def close(got, want):
        got = as_lists(got)
        assert [len(p) for p in got] == [len(p) for p in want]
        for p, q in zip(got, want):
            for r, s in zip(p, q):
                assert np.array(r) == pytest.approx(np.array(s), abs=1e-9)

    for join in ("round", "miter", "square", "bevel"):
        close(g2.offset(touching, -0.1, join=join), inner)
        assert g2.area(g2.offset(touching, -0.1, join=join)) == pytest.approx(1.44)
        close(g2.offset(overlapping, -0.1, join=join), inner)
        close(g2.offset(separate, -0.1, join=join), lists(box(0.1, 0.1, 0.9, 0.9), box(1.6, 0.1, 2.4, 0.9)))
    outer = lists(box(-0.1, -0.1, 2.1, 1.1))
    close(g2.offset(touching, 0.1, join="miter"), outer)
    assert g2.area(g2.offset(touching, 0.1, join="miter")) == pytest.approx(2.64)
    close(g2.offset(overlapping, 0.1, join="miter"), outer)
    close(g2.offset(separate, 0.1, join="miter"), lists(box(-0.1, -0.1, 1.1, 1.1), box(1.4, -0.1, 2.6, 1.1)))


# ---- simplify, area, orient, hull, points, pole ---------------------------------------------------


def test_simplify():
    dent = [[(0, 0), (0.5, 1e-4), (1, 0), (1, 1), (0, 1)]]
    assert as_lists(g2.simplify(dent, 1e-3)) == lists(box(0, 0, 1, 1))
    assert len(g2.simplify(dent, 1e-5)[0][0]) == 5


def test_area_signed_and_orient():
    outer_cw = [(0, 0), (0, 4), (4, 4), (4, 0)]
    hole_ccw = [(1, 1), (3, 1), (3, 3), (1, 3)]
    assert g2.area([outer_cw, hole_ccw]) == pytest.approx(12)
    assert g2.area([outer_cw, hole_ccw], signed=True) == pytest.approx(-12)
    o = g2.orient([outer_cw, hole_ccw])
    assert o[0].tolist() == [[0, 0], [4, 0], [4, 4], [0, 4]]
    assert o[1].tolist() == [[1, 1], [1, 3], [3, 3], [3, 1]]
    assert g2.area(o, signed=True) == pytest.approx(12)
    assert g2.area(g2.orient(o, ccw=False), signed=True) == pytest.approx(-12)
    assert g2.area([box(0, 0, 1, 1), box(2, 0, 4, 1)]) == pytest.approx(3)  # a list of polygons: the total


def test_convex_hull():
    pts = [(1, 1), (2, 0), (0, 0), (2, 2), (1, 0), (0, 2), (0, 1), (2, 2), (0.5, 1.5)]
    assert g2.convex_hull(pts).tolist() == [[0, 0], [2, 0], [2, 2], [0, 2]]
    assert g2.convex_hull([(0, 0), (1, 1), (2, 2)]).tolist() == [[0, 0], [2, 2]]


def test_contains_point_boundary_handling():
    p = [box(0, 0, 4, 4)[0], box(1, 1, 3, 3)[0]]
    pts = np.array([(0.5, 0.5), (2, 2), (5, 5), (0, 2), (1, 2), (4, 4), (1.0000001, 2)])
    assert g2.locate_points(p, pts).tolist() == [1, -1, -1, 0, 0, 0, -1]
    assert g2.contains_point(p, pts).tolist() == [True, False, False, False, False, False, False]
    assert g2.contains_point(p, pts, include_boundary=True).tolist() == [True, False, False, True, True, True, False]
    assert g2.locate_points(p, [(1.0000001, 2)], tol=1e-6).tolist() == [0]
    assert g2.contains_point(p, (0.5, 0.5)) is True
    assert g2.contains_point(p, (2, 2)) is False


def test_pole_of_inaccessibility():
    s = g2.pole_of_inaccessibility(box(0, 0, 2, 2), 1e-9)
    assert s.converged and s.radius == pytest.approx(1) and s.centre == pytest.approx([1, 1])
    r = g2.pole_of_inaccessibility(box(0, 0, 4, 2), 1e-4)
    assert r.converged and r.radius == pytest.approx(1) and r.centre == pytest.approx([2, 1])
    # L: tangent to x=0, y=0 and through the reflex vertex (1,1): c = 2 - sqrt2
    c = 2 - math.sqrt(2)
    lp = g2.pole_of_inaccessibility([[(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]], 1e-7)
    assert c - 1e-7 <= lp.radius <= c + 1e-12
    assert lp.centre == pytest.approx([c, c], abs=1e-3)
    # a ridge with a very fine tolerance stops at the cell budget with the right radius
    rb = g2.pole_of_inaccessibility(box(0, 0, 4, 2), 1e-12, max_cells=10_000)
    assert not rb.converged and rb.radius == pytest.approx(1)


NON_FINITE_POLE = """
import sys

if sys.platform == "linux":  # macOS refuses the limit, Windows has no resource module
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
from adacpp import geom2d as g2

bad = float(sys.argv[1])
square = [(0, 0), (4, 0), (4, 4), (0, 4)]
for poly in ([[(0, 0), (4, 0), (4, bad), (0, 4)]], [square, [(1, 1), (2, 1), (2, bad)]]):
    try:
        result = g2.pole_of_inaccessibility(poly, 1e-3)
    except ValueError as e:
        assert "pole_of_inaccessibility point is not finite" in str(e), e
    else:
        raise AssertionError(result)
"""


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_pole_of_inaccessibility_refuses_points_that_are_not_finite(bad):
    # In a process with a time limit and, on Linux, a memory limit: a search over an unbounded box ends only with the memory.
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    run = subprocess.run(
        [sys.executable, "-c", NON_FINITE_POLE, bad], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert run.returncode == 0, run.stderr[-2000:]
