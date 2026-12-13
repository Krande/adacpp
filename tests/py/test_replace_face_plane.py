"""replace_face_plane / replace_face_planes / sew_solid on synthetic geometry.

Planar faces are moved onto new exact planes (small tilts and offsets, as when almost-coplanar plate faces are
snapped onto one plane) and their neighbours, planar or curved, are re-intersected.
"""

import math

import numpy as np
import pytest

from adacpp import cad

TILT = 4e-4


def _translate(shape, dx, dy, dz, copy=True):
    return cad.transform(shape, [1, 0, 0, dx, 0, 1, 0, dy, 0, 0, 1, dz], copy)


def _faces_with_normal(shape, normal, at=None):
    """Indices (faces() order) of the planar faces whose plane normal is +-normal (and that pass through `at`)."""
    n = np.asarray(normal, float)
    out = []
    for i, f in enumerate(cad.faces(shape)):
        pl = cad.face_plane(f)
        if pl is None:
            continue
        o, fn = (np.asarray(v, float) for v in pl)
        if abs(abs(fn @ n) - 1.0) > 1e-9:
            continue
        if at is not None and abs((np.asarray(at, float) - o) @ fn) > 1e-9:
            continue
        out.append(i)
    return out


def _face_points(shape, index, n=9):
    """Exact samples on every edge of face `index`."""
    face = cad.faces(shape)[index]
    return np.asarray([p for edge in cad.edge_samples(face, n) for p in edge], float)


def _dist_to_plane(points, origin, normal):
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    return np.abs((points - np.asarray(origin, float)) @ n)


def _surface_types(shape):
    return [cad.face_surface_type(f) for f in cad.faces(shape)]


def _check(shape, before, report):
    assert cad.is_valid(shape)
    assert cad.shape_type(shape) == "solid"
    assert len(cad.faces(shape)) == len(cad.faces(before))
    assert _surface_types(shape) == _surface_types(before)  # same faces, same order, same surface kinds
    assert report["valid"]
    assert report["n_faces"] == len(cad.faces(before))
    assert report["volume_before"] == pytest.approx(cad.volume(before))
    assert report["volume_after"] == pytest.approx(cad.volume(shape))
    assert report["volume_change"] == pytest.approx(report["volume_after"] - report["volume_before"])


def _tilted(angle, about="x"):
    """Normal of the z plane tilted by `angle` about the x (or y) axis."""
    if about == "x":
        return (0.0, -math.sin(angle), math.cos(angle))
    return (math.sin(angle), 0.0, math.cos(angle))


@pytest.mark.parametrize("located", [False, True])
def test_box_tilt_one_face(located):
    box = cad.make_box(100, 50, 10)  # centred: top at z = 5
    if located:
        box = _translate(box, 10, 20, 30, copy=False)
    off = np.array([10, 20, 30.0]) if located else np.zeros(3)
    top = _faces_with_normal(box, (0, 0, 1), at=off + (0, 0, 5))
    assert len(top) == 1
    normal = _tilted(TILT)
    out, rep = cad.replace_face_plane(box, top, tuple(off + (0, 0, 5)), normal)
    _check(out, box, rep)
    assert _dist_to_plane(_face_points(out, top[0]), off + (0, 0, 5), normal).max() < 1e-9
    zs = sorted({round(p[2] - off[2], 9) for p in cad.vertex_points(out)})
    dz = 25 * math.tan(TILT)
    assert zs == pytest.approx([-5, 5 - dz, 5 + dz])
    assert rep["volume_change"] == pytest.approx(0.0, abs=1e-6)  # tilted about the face's centre line
    assert rep["max_vertex_shift"] == pytest.approx(dz, rel=1e-6)
    assert rep["n_moved_vertices"] == 4
    assert rep["n_changed_edges"] == 4


def test_box_offset_one_face_volume():
    box = cad.make_box(100, 50, 10)
    top = _faces_with_normal(box, (0, 0, 1), at=(0, 0, 5))
    out, rep = cad.replace_face_plane(box, top, (0, 0, 5.75), (0, 0, -1))  # either normal sense
    _check(out, box, rep)
    assert rep["volume_change"] == pytest.approx(100 * 50 * 0.75, rel=1e-9)
    assert cad.face_plane(cad.faces(out)[top[0]])[1] == pytest.approx((0, 0, 1))  # orientation kept


def _plate_with_hole(r=8.0):
    plate = cad.make_box(100, 50, 10)
    drill = _translate(cad.make_cylinder(r, 30), 0, 0, -15)
    return cad.boolean("DIFFERENCE", plate, drill)


def test_plate_with_hole_tilt():
    r = 8.0
    plate = _plate_with_hole(r)
    top = _faces_with_normal(plate, (0, 0, 1), at=(0, 0, 5))
    assert len(top) == 1
    normal = _tilted(TILT, about="y")
    out, rep = cad.replace_face_plane(plate, top, (0, 0, 5), normal)
    _check(out, plate, rep)
    pts = _face_points(out, top[0], 17)
    assert _dist_to_plane(pts, (0, 0, 5), normal).max() < 1e-7
    # the hole edge is the exact plane/cylinder intersection: an ellipse on the cylinder r = 8
    rad = np.hypot(pts[:, 0], pts[:, 1])
    on_hole = np.abs(rad - r) < 1e-3
    assert on_hole.sum() >= 17
    assert np.abs(rad[on_hole] - r).max() < 1e-7
    assert np.ptp(pts[on_hole, 2]) == pytest.approx(2 * r * math.tan(TILT), rel=1e-3)
    assert rep["volume_change"] == pytest.approx(0.0, abs=1e-5)
    # the cylinder face keeps its surface and its bottom circle
    cyl = [i for i, t in enumerate(_surface_types(out)) if t == "cylinder"]
    assert len(cyl) == 1
    cpts = _face_points(out, cyl[0], 17)
    assert np.abs(np.hypot(cpts[:, 0], cpts[:, 1]) - r).max() < 1e-7


def test_plate_with_hole_offset_keeps_circle():
    r = 8.0
    plate = _plate_with_hole(r)
    top = _faces_with_normal(plate, (0, 0, 1), at=(0, 0, 5))
    out, rep = cad.replace_face_plane(plate, top, (0, 0, 5.5), (0, 0, 1))
    _check(out, plate, rep)
    pts = _face_points(out, top[0], 17)
    hole = pts[np.abs(np.hypot(pts[:, 0], pts[:, 1]) - r) < 1e-6]
    assert len(hole) >= 17 and np.allclose(hole[:, 2], 5.5, atol=1e-9)  # still a circle, now at z = 5.5
    assert rep["volume_change"] == pytest.approx((100 * 50 - math.pi * r * r) * 0.5, rel=1e-7)


def _d_plate():
    """A plate with one rounded end: its top face meets a cylinder side (at a right angle)."""
    plate = cad.make_box(100, 50, 10)
    end = _translate(cad.make_cylinder(25, 10), 50, 0, -5)
    return cad.boolean("UNION", plate, end)


def test_tilt_face_next_to_cylinder_side():
    d = _d_plate()
    tops = _faces_with_normal(d, (0, 0, 1), at=(0, 0, 5))
    assert tops  # (the union may leave the box and disc tops as two faces: both move, onto one plane)
    normal = _tilted(TILT)
    out, rep = cad.replace_face_plane(d, tops, (0, 0, 5), normal)
    _check(out, d, rep)
    for i in tops:
        assert _dist_to_plane(_face_points(out, i, 17), (0, 0, 5), normal).max() < 1e-7
    cyl = [i for i, t in enumerate(_surface_types(out)) if t == "cylinder"]
    assert cyl
    for i in cyl:
        cpts = _face_points(out, i, 17)
        assert np.abs(np.hypot(cpts[:, 0] - 50, cpts[:, 1]) - 25).max() < 1e-7
    # the D is symmetric about y = 0 (GProp integrates the re-intersected curved boundary to ~1e-8 relative)
    assert rep["volume_change"] == pytest.approx(0.0, abs=1e-7 * rep["volume_before"])


def test_tilt_two_opposite_faces():
    plate = _plate_with_hole()
    top = _faces_with_normal(plate, (0, 0, 1), at=(0, 0, 5))[0]
    bot = _faces_with_normal(plate, (0, 0, 1), at=(0, 0, -5))[0]
    nt, nb = _tilted(TILT), _tilted(-TILT, about="y")
    out, rep = cad.replace_face_planes(plate, [(top, (0, 0, 5), nt), (bot, (0, 0, -5.2), nb)])
    _check(out, plate, rep)
    assert _dist_to_plane(_face_points(out, top, 17), (0, 0, 5), nt).max() < 1e-7
    assert _dist_to_plane(_face_points(out, bot, 17), (0, 0, -5.2), nb).max() < 1e-7
    assert rep["volume_change"] == pytest.approx((100 * 50 - math.pi * 64) * 0.2, rel=1e-6)
    assert rep["n_moved_faces"] == 2


def test_tilt_two_adjacent_faces():
    box = cad.make_box(100, 50, 10)
    top = _faces_with_normal(box, (0, 0, 1), at=(0, 0, 5))[0]
    side = _faces_with_normal(box, (1, 0, 0), at=(50, 0, 0))[0]
    ns = (math.cos(TILT), 0.0, math.sin(TILT))
    out, rep = cad.replace_face_planes(box, [(top, (0, 0, 5), _tilted(TILT)), (side, (50.3, 0, 0), ns)])
    _check(out, box, rep)
    assert _dist_to_plane(_face_points(out, side), (50.3, 0, 0), ns).max() < 1e-9
    assert _dist_to_plane(_face_points(out, top), (0, 0, 5), _tilted(TILT)).max() < 1e-9


def test_unchanged_plane_is_identity():
    plate = _plate_with_hole()
    top = _faces_with_normal(plate, (0, 0, 1), at=(0, 0, 5))
    out, rep = cad.replace_face_plane(plate, top, (3, 4, 5), (0, 0, 1))
    _check(out, plate, rep)
    assert rep["max_vertex_shift"] < 1e-12
    assert rep["volume_change"] == pytest.approx(0.0, abs=1e-9)


def _stadium():
    """A plate with both ends rounded: its long side faces are tangent to the end cylinders."""
    s = cad.make_box(100, 50, 10)
    for x in (-50, 50):
        s = cad.boolean("UNION", s, _translate(cad.make_cylinder(25, 10), x, 0, -5))
    return s


def test_tangent_neighbour_is_refused():
    s = _stadium()
    side = _faces_with_normal(s, (0, 1, 0), at=(0, 25, 0))
    assert len(side) == 1
    # rotate the side face about z: it no longer meets the tangent end cylinders near the old edges
    with pytest.raises(RuntimeError, match="replace_face_plane"):
        cad.replace_face_plane(s, side, (0, 25, 0), (math.sin(TILT), math.cos(TILT), 0.0))


def test_bad_input():
    plate = _plate_with_hole()
    n = len(cad.faces(plate))
    top = _faces_with_normal(plate, (0, 0, 1), at=(0, 0, 5))
    cyl = [i for i, t in enumerate(_surface_types(plate)) if t == "cylinder"]
    with pytest.raises(IndexError):
        cad.replace_face_plane(plate, [n], (0, 0, 5), (0, 0, 1))
    with pytest.raises(IndexError):
        cad.replace_face_plane(plate, [-1], (0, 0, 5), (0, 0, 1))
    with pytest.raises(ValueError, match="not planar"):
        cad.replace_face_plane(plate, cyl, (0, 0, 5), (0, 0, 1))
    with pytest.raises(ValueError, match="60 degrees"):
        cad.replace_face_plane(plate, top, (0, 0, 5), (1, 0, 0))
    with pytest.raises(ValueError, match="zero plane normal"):
        cad.replace_face_plane(plate, top, (0, 0, 5), (0, 0, 0))
    with pytest.raises(ValueError, match="listed twice"):
        cad.replace_face_plane(plate, top + top, (0, 0, 5), (0, 0, 1))
    with pytest.raises(ValueError, match="no faces"):
        cad.replace_face_plane(plate, [], (0, 0, 5), (0, 0, 1))
    two = cad.boolean("UNION", cad.make_box(1, 1, 1), _translate(cad.make_box(1, 1, 1), 5, 0, 0))
    with pytest.raises(ValueError, match="exactly one solid"):
        cad.replace_face_plane(two, [0], (0, 0, 0.5), (0, 0, 1))


def test_collapsing_move_is_refused():
    # the top face pushed through the bottom: the rebuilt solid is not valid / has no positive volume
    box = cad.make_box(100, 50, 10)
    top = _faces_with_normal(box, (0, 0, 1), at=(0, 0, 5))
    with pytest.raises(RuntimeError, match="replace_face_plane"):
        cad.replace_face_plane(box, top, (0, 0, -8), (0, 0, 1))


def test_sew_solid():
    plate = _plate_with_hole()
    faces = cad.faces(plate)
    solid = cad.sew_solid(faces)
    assert cad.shape_type(solid) == "solid"
    assert cad.is_valid(solid)
    assert cad.volume(solid) == pytest.approx(cad.volume(plate), rel=1e-9)
    assert len(cad.faces(solid)) == len(faces)
    with pytest.raises(RuntimeError, match="sew_solid"):
        cad.sew_solid(faces[1:])  # open
    with pytest.raises(ValueError, match="no faces"):
        cad.sew_solid([])
    box2 = _translate(cad.make_box(1, 1, 1), 500, 0, 0)
    with pytest.raises(RuntimeError, match="sew_solid"):
        cad.sew_solid(faces + cad.faces(box2))  # two shells


def test_sew_solid_after_replace():
    plate = _plate_with_hole()
    top = _faces_with_normal(plate, (0, 0, 1), at=(0, 0, 5))
    out, _ = cad.replace_face_plane(plate, top, (0, 0, 5), _tilted(TILT))
    solid = cad.sew_solid(cad.faces(out))
    assert cad.volume(solid) == pytest.approx(cad.volume(out), rel=1e-9)
