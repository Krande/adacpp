"""adacpp.clash and adacpp.cad.find_beam_joints with malformed input: a ValueError that says which mesh or
member is wrong, never the end of the process and never a result measured from it.

Whatever could read outside an array runs in a process of its own.
"""

import math
import os
import subprocess
import sys

import numpy as np
import pytest

adacpp = pytest.importorskip("adacpp")
clash = pytest.importorskip("adacpp.clash")

NAN, INF = math.nan, math.inf
A = ("a", "ga", (0, 0, 0), (1, 0, 0), 0.1, "I")
B = ("b", "gb", (0, 0, 0), (0, 1, 0), 0.1, "I")
UP = (0.0, 0.0, 1.0)


def _box(x=0.0):
    return np.array([[i, j, k] for i in (x, x + 1) for j in (0, 1) for k in (0, 1)], dtype=float)


TRIANGLES = np.array(
    [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1)]
    + [(2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)],
    dtype=np.uint32,
)
SQUARE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)


def _with(member, **change):
    names = ("name", "guid", "p1", "p2", "reach", "section")
    return tuple(change.get(n, v) for n, v in zip(names, member))


# --- find_beam_joints ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad, words",
    [
        ("()", "member 1 has length 0, expected 6"),
        ("('b', 'gb', (0, 0, 0), (0, 1, 0), 0.1)", "member 1 has length 5, expected 6"),
        ("('b', 'gb', (0, 0), (0, 1, 0), 0.1, 'I')", "member 1: p1 has length 2, expected 3"),
        ("('b', 'gb', (0, 0, 0), (), 0.1, 'I')", "member 1: p2 has length 0, expected 3"),
    ],
)
def test_a_short_member_or_point_is_refused(bad, words):
    code = f"""
import sys

if sys.platform == "linux":  # macOS refuses the limit, Windows has no resource module
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
import adacpp.cad

try:
    got = adacpp.cad.find_beam_joints([{A!r}, {bad}])
except ValueError as e:
    assert {words!r} in str(e), e
else:
    raise AssertionError(got)
"""
    run = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, (run.returncode, run.stderr[-2000:])


@pytest.mark.parametrize(
    "bad, words",
    [
        (B + (1,), "member 1 has length 7, expected 6"),
        (7, "member 1 is not a sequence"),
        (np.array(1.0), "member 1 is not a sequence"),
        (_with(B, p1=(0, 0, 0, 0)), "member 1: p1 has length 4, expected 3"),
        (_with(B, p2=None), "member 1: p2 is not a sequence"),
        (_with(B, p1=(0, "x", 0)), r"member 1: p1\[1\] is not a number"),
        (_with(B, reach=None), "member 1: reach is not a number"),
        (_with(B, name=None), "member 1: name is not a string"),
        (_with(B, section=5), "member 1: section is not a string"),
        (_with(B, p1=(NAN, 0, 0)), r"member 1 \(b\): p1 is \(nan, 0, 0\)"),
        (_with(B, p2=(0, INF, 0)), r"member 1 \(b\): p2 is \(0, inf, 0\)"),
        (_with(B, reach=NAN), r"member 1 \(b\): reach is nan"),
        (_with(B, reach=INF), r"member 1 \(b\): reach is inf"),
        (_with(B, reach=-0.1), r"member 1 \(b\): reach is -0.1"),
    ],
)
def test_a_malformed_member_is_refused(bad, words):
    with pytest.raises(ValueError, match=words):
        adacpp.cad.find_beam_joints([A, bad])


@pytest.mark.parametrize("name", ["out_of_plane_tol", "point_tol"])
@pytest.mark.parametrize("value", [NAN, INF, -1e-3])
def test_a_tolerance_that_is_no_length_is_refused(name, value):
    with pytest.raises(ValueError, match=f"{name} is {value:g}"):
        adacpp.cad.find_beam_joints([A, B], **{name: value})


def test_members_and_points_may_be_any_sequence():
    expected = adacpp.cad.find_beam_joints([A, B])
    assert len(expected) == 1
    row = np.empty(6, dtype=object)
    row[:] = _with(B, p1=np.zeros(3), p2=np.array([0, 1, 0], dtype=np.float32), reach=np.float64(0.1))
    for b in (list(B), _with(B, p1=[0, 0, 0], p2=[0.0, 1.0, 0.0]), row):
        assert adacpp.cad.find_beam_joints([list(A), b]) == expected
    # Zero is a tolerance: these two axes meet exactly.
    assert adacpp.cad.find_beam_joints([A, B], out_of_plane_tol=0.0, point_tol=0.0) == expected


# --- find_convex_contacts ------------------------------------------------------------------------------


@pytest.mark.parametrize("hull", [True, False])
@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_a_vertex_that_is_not_finite_is_refused(value, hull):
    # Each vertex and axis: what a NaN did depended on where it stood.
    for vertex in range(8):
        for axis in range(3):
            bad = _box(1.0)
            bad[vertex, axis] = value
            with pytest.raises(ValueError, match=f"mesh 1: vertex {vertex} is "):
                clash.find_convex_contacts([_box(), bad], [TRIANGLES, TRIANGLES], hull=hull)


@pytest.mark.parametrize(
    "name, values",
    [
        ("security_margin", [NAN, INF, -INF]),
        ("min_contact_area", [NAN, INF, -1.0]),
        ("line_contact_thickness", [NAN, INF, -1.0]),
    ],
)
def test_an_option_that_means_nothing_is_refused(name, values):
    for value in values:
        with pytest.raises(ValueError, match=f"{name} is {value:g}"):
            clash.find_convex_contacts([_box(), _box(1.0)], **{name: value})


def test_a_negative_margin_keeps_the_pairs_that_overlap_deeper():
    boxes = [_box(), _box(0.75)]
    assert clash.find_convex_contacts(boxes, security_margin=-0.125)["pairs"].tolist() == [[0, 1]]
    assert clash.find_convex_contacts(boxes, security_margin=-0.5)["pairs"].tolist() == []


@pytest.mark.parametrize(
    "bad, words",
    [
        (TRIANGLES.astype(np.int64) + 2**32, "mesh 1: triangles must be whole numbers"),
        (TRIANGLES.astype(np.int64) - 1, "mesh 1: triangles must be whole numbers"),
        (TRIANGLES + 0.5, "mesh 1: triangles must be whole numbers"),
        (TRIANGLES[:3, :2], r"mesh 1: triangles must be \(n, 3\), got shape \(3, 2\)"),
        (TRIANGLES + np.uint32(1), "mesh 1: triangle 2 indexes past its 8 vertices"),
        ((), "mesh 1 has 8 vertices and no triangles"),
    ],
)
def test_malformed_triangles_are_refused(bad, words):
    boxes = [_box(), _box(1.0)]
    with pytest.raises(ValueError, match=words):
        clash.find_convex_contacts(boxes, [TRIANGLES, bad], hull=False)
    # A mesh to be hulled is measured from its vertices alone.
    assert clash.find_convex_contacts(boxes, [TRIANGLES, bad])["pairs"].tolist() == [[0, 1]]


def test_rows_of_another_width_are_refused_not_reshaped():
    with pytest.raises(ValueError, match=r"mesh 1: vertices must be \(n, 3\), got shape \(12, 2\)"):
        clash.find_convex_contacts([_box(), _box(1.0).reshape(12, 2)])
    with pytest.raises(ValueError, match=r"points must be \(n, 3\), got shape \(3, 4\)"):
        clash.convex_hull(np.zeros((3, 4)))


def test_empty_meshes_and_flat_lists_are_still_taken():
    for empty in ((), np.zeros((0, 3)), np.zeros((0, 2))):
        for hull in (True, False):
            r = clash.find_convex_contacts([_box(), empty, _box(1.0)], [TRIANGLES, (), TRIANGLES], hull=hull)
            assert r["pairs"].tolist() == [[0, 2]]
            assert r["degenerate"] == []
    assert clash.find_convex_contacts([_box().ravel(), _box(1.0).ravel().tolist()])["pairs"].tolist() == [[0, 1]]
    assert clash.find_convex_contacts([])["pairs"].shape == (0, 2)


# --- the parts: patch_area, convex_hull, candidate_pairs -------------------------------------------------


@pytest.mark.parametrize(
    "points, normal, thickness, words",
    [
        (SQUARE, (0, 0, 0), 1e-3, "the patch normal has length 0"),
        (SQUARE, (1e-200, 0, 0), 1e-3, "the patch normal has length 0"),
        (SQUARE, (1e200, 0, 0), 1e-3, "the patch normal has length inf"),
        (SQUARE, (NAN, 0, 1), 1e-3, r"the patch normal is \(nan, 0, 1\)"),
        (SQUARE[:2], (0, 0, INF), 1e-3, r"the patch normal is \(0, 0, inf\)"),
        (np.vstack([SQUARE, [0, NAN, 0]]), UP, 1e-3, r"patch point 4 is \(0, nan, 0\)"),
        ([[0, 0, 0], [INF, 0, 0]], UP, 1e-3, r"patch point 1 is \(inf, 0, 0\)"),
        (SQUARE, UP, NAN, "line_contact_thickness is nan"),
        (SQUARE, UP, -1e-3, "line_contact_thickness is -0.001"),
    ],
)
def test_a_patch_without_an_area_is_refused(points, normal, thickness, words):
    with pytest.raises(ValueError, match=words):
        clash.patch_area(points, normal, thickness)


def test_a_line_contact_needs_no_normal():
    assert clash.patch_area(SQUARE[:2], (0, 0, 0), 1e-3) == 1e-3


@pytest.mark.parametrize("value", [NAN, INF])
def test_the_hull_of_points_that_are_not_finite_is_refused(value):
    bad = _box()
    bad[5, 2] = value
    with pytest.raises(ValueError, match=f"points: vertex 5 is .*{value}"):
        clash.convex_hull(bad)


def test_the_broad_phase_refuses_nan():
    lo, hi = np.zeros((2, 3)), np.ones((2, 3))
    for margin in (NAN, INF, -INF):
        with pytest.raises(ValueError, match=f"security_margin is {margin}"):
            clash.candidate_pairs(lo, hi, margin)
    hi[1, 2] = NAN
    with pytest.raises(ValueError, match="box 1 has a NaN coordinate"):
        clash.candidate_pairs(lo, hi, 0.0)
