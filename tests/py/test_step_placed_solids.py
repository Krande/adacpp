"""What the native STEP writer keeps of a definition: its holes, a placement's mirror, an extrusion direction.

Each used to be lost with nothing counted. A hollow section came out solid where it was revolved or a
boolean's operand, a mirrored placement was written as a half turn, and the axis of an extruded surface was
written as a DIRECTION where the format has a VECTOR, which the reader took for +Z.

Everything is measured on what is read back: by OCC where it reads the entity, else by the native reader. OCC
transfers no EXTRUDED_AREA_SOLID, REVOLVED_AREA_SOLID or BOOLEAN_RESULT.
"""

import math
import re
import struct
from itertools import pairwise

import numpy as np
import pytest
from ngeom_blob import (
    BOOLEAN_RESULT,
    EDGE_CURVE,
    EDGE_LOOP,
    EXTRUDED_SOLID,
    FACE_BOUND,
    FACE_SURFACE,
    ORIENTED_EDGE,
    PLANE,
    Ngeom,
)

cad = pytest.importorskip("adacpp.cad")

PLACEMENT1, BSPLINE_CURVE, SURF_LIN_EXTRUSION = 2, 22, 46
REVOLVED_SOLID, SPHERE_SOLID, CONNECTED_FACE_SET = 51, 53, 66


def rectangle(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


OUTER = rectangle(2, 0, 4, 3)
VOIDS = [rectangle(2.2, 0.2, 3.8, 1.2), rectangle(2.5, 1.7, 3.5, 2.8)]
ANGLE = [(0, 0), (3, 0), (3, 0.5), (0.5, 0.5), (0.5, 2), (0, 2)]  # unequal legs: no symmetry at all
AREA_ANGLE = 3 * 0.5 + 0.5 * 1.5

# 4x4 affines by rows: a mirror in x with a turn and a move, a mirror in all axes, a shear, a stretch along z
TURN = np.array([[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]])


def affine(m, move=(0, 0, 0)):
    a = np.eye(4)
    a[:3, :3] = m
    a[:3, 3] = move
    return a


MIRRORS = {
    "x": affine(TURN @ np.diag([-1.0, 1, 1]), (5, -2, 7)),
    "y": affine(np.diag([1.0, -1, 1])),
    "z": affine(np.diag([1.0, 1, -1]) @ TURN, (1, 1, 1)),
    "all": affine(-TURN, (0, 0, 3)),
}
SHEAR = affine(np.array([[1, 0.6, 0], [0, 0.8, 0], [0, 0, 1.0]]), (1, 2, 3))  # its columns have length 1
STRETCH = affine(np.diag([1.0, 1, 2]))
mirrored = pytest.mark.parametrize("mirror", list(MIRRORS))


def placed(points, m):
    return np.asarray(points, float) @ m[:3, :3].T + m[:3, 3]


def polygon_area(pts):
    x, y = np.asarray(pts, float).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def first_moment(pts):
    """The integral of x over the polygon: what a turn of one radian about y sweeps."""
    x, y = np.asarray(pts, float).T
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    return float(np.sum((x + x1) * (x * y1 - x1 * y))) / 6.0


# -- records ---------------------------------------------------------------------------------------------


def extrusion(g, outlines, depth=1.0, loc=(0, 0, 0), axis=(0, 0, 1), ref=(1, 0, 0), direction=(0, 0, 1)):
    profile = g.profile([g.poly_bound(o) for o in outlines])
    return g.add(EXTRUDED_SOLID, struct.pack("<ii4d", profile, g.placement3(loc, axis, ref), *direction, depth))


def revolve(g, outlines, angle, loc=(0, 0, 0), axis=(0, 0, 1), ref=(1, 0, 0), origin=(0, 0, 0), about=(0, 1, 0)):
    profile = g.profile([g.poly_bound(o) for o in outlines])
    turn = g.add(PLACEMENT1, struct.pack("<6d", *origin, *about))
    return g.add(REVOLVED_SOLID, struct.pack("<iiid", profile, g.placement3(loc, axis, ref), turn, angle))


def boolean(g, op, a, b):
    return g.add(BOOLEAN_RESULT, struct.pack("<iii", op, a, b))


def write(tmp_path, blob, *placements):
    """The stats and the file of `blob`'s solid, written once for each placement."""
    out = tmp_path / "out.stp"
    if placements:
        record = ("solid", blob, None, [[float(v) for v in m.T.reshape(-1)] for m in placements])
    else:
        record = ("solid", blob)
    stats = cad.stream_ngeom_to_step([record], str(out))
    return stats, out.read_bytes()


# -- measuring -------------------------------------------------------------------------------------------


def native_mesh(tmp_path, data, step=20.0):
    """The native reader's mesh: its triangles, an array of three corners each."""
    path = tmp_path / "back.stp"
    path.write_bytes(data)
    mesh = cad.stream_step_to_meshes(str(path), deflection=1e-3, angular_deg=step)
    return np.array(mesh.positions, float).reshape(-1, 3)[np.array(mesh.indices, int).reshape(-1, 3)]


def mesh_volume(t):
    """Signed: positive if the faces look outwards. The mesh has no walls round a revolved section's void."""
    return float(np.sum(t[:, 0] * np.cross(t[:, 1], t[:, 2]))) / 6.0


def mesh_area(t):
    return 0.5 * float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def extents(points):
    p = np.asarray(points).reshape(-1, 3)
    return np.array([p.min(axis=0), p.max(axis=0)])


def native_volume(tmp_path, data, step=20.0):
    return mesh_volume(native_mesh(tmp_path, data, step))


def records(tmp_path, data):
    """The records that the native STEP reader makes of the file: [(tag, payload)]."""
    path = tmp_path / "back.stp"
    path.write_bytes(data)
    blob, _ = cad.stream_step_to_ngeom(str(path))
    blob = bytes(blob)
    (n,) = struct.unpack_from("<i", blob, 12)
    at, out = 16, []
    for _ in range(n):
        tag, size = struct.unpack_from("<ii", blob, at)
        out.append((tag, blob[at + 8 : at + 8 + size]))
        at += 8 + size
    return out


def revolved_solid(tmp_path, data):
    """The revolved solid that the native reader finds, built by OCC."""
    recs = records(tmp_path, data)
    (payload,) = [p for t, p in recs if t == REVOLVED_SOLID]
    profile, position, turn, angle = struct.unpack("<iiid", payload)
    _, _, n = struct.unpack_from("<iii", recs[profile][1])
    loops = []
    for bound in struct.unpack_from(f"<{n}i", recs[profile][1], 12):
        loop = recs[struct.unpack_from("<i", recs[bound][1])[0]][1]
        (count,) = struct.unpack_from("<i", loop)
        loops.append(np.array(struct.unpack_from(f"<{3 * count}d", loop, 4)).reshape(-1, 3))
    o, z, x = np.array(struct.unpack("<9d", recs[position][1])).reshape(3, 3)
    frame = np.c_[x, np.cross(z, x), z]
    origin, about = np.array(struct.unpack("<6d", recs[turn][1])).reshape(2, 3)

    def segments(loop):
        return [[0.0, *p, *q] for p, q in zip(loop.tolist(), np.roll(loop, -1, axis=0).tolist())]

    return cad.build_revolved_area_solid(
        segments(loops[0]),
        [segments(v) for v in loops[1:]],
        tuple(o),
        tuple(z),
        tuple(x),
        tuple(o + frame @ origin),
        tuple(frame @ about),
        math.degrees(angle),
        True,
    )


def occ_solid(data):  # not read_step_bytes: its length unit depends on what the process read before
    (solid,) = [s for shape in cad.read_step_shapes(data) for s in cad.solids(shape.shape)]
    assert cad.is_valid(solid)
    return solid


def occ_shell(data):
    """A B-rep whose faces come from the source as they are: OCC sews no solid of them, but has their volume."""
    (shape,) = [s.shape for s in cad.read_step_shapes(data)]
    assert cad.is_valid(shape)
    return shape


def assert_corners(solid, corners, tol=1e-5):
    v = np.array(cad.vertex_points(solid))
    assert np.linalg.norm(np.asarray(corners)[:, None] - v[None], axis=2).min(axis=1).max() < tol


def prism_corners(outline, depth):
    return [(x, y, z) for z in (0, depth) for x, y in outline]


# -- holes -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("voids", [1, 2])
@pytest.mark.parametrize("angle", [1.25, 2 * math.pi])
def test_revolved_hollow_section(angle, voids, tmp_path):
    g = Ngeom()
    blob = g.blob(revolve(g, [OUTER, *VOIDS[:voids]], angle, loc=(1, 2, 3), axis=(1, 0, 0), ref=(0, 1, 0)))
    stats, data = write(tmp_path, blob)
    assert (stats["solids_out"], stats["solids_skipped"], stats["drop_reasons"]) == (1, 0, {})
    assert len(re.findall(rb"ARBITRARY_PROFILE_DEF_WITH_VOIDS", data)) == 1
    solid = revolved_solid(tmp_path, data)
    expected = angle * (first_moment(OUTER) - sum(first_moment(v) for v in VOIDS[:voids]))
    assert cad.volume(solid) == pytest.approx(expected, rel=1e-6)
    assert len(cad.faces(solid)) == 4 * (1 + voids) + (2 if angle < 6 else 0)


@pytest.mark.parametrize("sense", [1, -1])
def test_hollow_section_as_boolean_operand(sense, tmp_path):
    outer, void = rectangle(0, 0, 2, 1), rectangle(0.25, 0.25, 1.5, 0.75)[::sense]
    g = Ngeom()
    tube = extrusion(g, [outer, void], depth=4)
    cutter = extrusion(g, [rectangle(-1, -1, 3, 3)], depth=2, loc=(0, 0, 3))
    stats, data = write(tmp_path, g.blob(boolean(g, 0, tube, cutter)))
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    mesh = native_mesh(tmp_path, data)
    assert mesh_volume(mesh) == pytest.approx(3 * (2 * 1 - 1.25 * 0.5), rel=1e-5)
    assert np.allclose(extents(mesh), [(0, 0, 0), (2, 1, 3)], atol=1e-5)


def unwritable_void(g):
    loop = g.add(EDGE_LOOP, struct.pack("<i", 0))
    return g.profile([g.poly_bound(OUTER), g.add(FACE_BOUND, struct.pack("<ii", loop, 1))])


@pytest.mark.parametrize("kind", ["revolve", "extrusion", "operand"])
def test_a_void_that_cannot_be_written_skips_the_solid(kind, tmp_path):
    g = Ngeom()
    if kind == "revolve":
        turn = g.add(PLACEMENT1, struct.pack("<6d", 0, 0, 0, 0, 1, 0))
        root = g.add(REVOLVED_SOLID, struct.pack("<iiid", unwritable_void(g), g.placement3(), turn, 1.0))
    else:
        root = g.add(EXTRUDED_SOLID, struct.pack("<ii4d", unwritable_void(g), g.placement3(), 0, 0, 1, 1))
        if kind == "operand":
            root = boolean(g, 0, root, extrusion(g, [OUTER]))
    stats, data = write(tmp_path, g.blob(root))
    assert (stats["solids_out"], stats["solids_skipped"]) == (0, 1)
    assert stats["drop_reasons"] == {"profile:void-not-written": 1}
    assert b"POLYLINE" not in data


# -- mirrors ---------------------------------------------------------------------------------------------


@mirrored
@pytest.mark.parametrize("void", [False, True])
def test_mirrored_extrusion(mirror, void, tmp_path):
    hole = rectangle(0.1, 0.1, 0.4, 1.5)
    g = Ngeom()
    blob = g.blob(extrusion(g, [ANGLE, hole] if void else [ANGLE], depth=2))
    stats, data = write(tmp_path, blob, MIRRORS[mirror])
    assert (stats["solids_out"], stats["faces_dropped"], stats["drop_reasons"]) == (1, 0, {})
    solid = occ_solid(data)
    expected = 2 * (AREA_ANGLE - (polygon_area(hole) if void else 0))
    assert cad.volume(solid) == pytest.approx(expected, rel=1e-6)
    assert_corners(solid, placed(prism_corners(ANGLE, 2), MIRRORS[mirror]))
    assert native_volume(tmp_path, data) == pytest.approx(expected, rel=1e-5)


@mirrored
def test_mirrored_revolve(mirror, tmp_path):
    outline = [(x + 1, y) for x, y in ANGLE]
    g = Ngeom()
    blob = g.blob(revolve(g, [outline], 1.0, loc=(1, 0, 2), axis=(0, 1, 0), ref=(1, 0, 0), about=(0, 1, 0)))
    _, plain = write(tmp_path, blob)
    stats, data = write(tmp_path, blob, MIRRORS[mirror])
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    before, after = revolved_solid(tmp_path, plain), revolved_solid(tmp_path, data)
    assert cad.volume(after) == pytest.approx(first_moment(outline), rel=1e-6)
    assert_corners(after, placed(cad.vertex_points(before), MIRRORS[mirror]))
    # the ends alone would also fit a turn the long way round
    assert native_volume(tmp_path, data, step=2.0) == pytest.approx(first_moment(outline), rel=1e-3)


@mirrored
def test_mirrored_boolean(mirror, tmp_path):
    g = Ngeom()
    body = extrusion(g, [ANGLE], depth=2, direction=(0.6, 0, 0.8))
    notch = extrusion(g, [rectangle(2, -1, 4, 1)], depth=1, loc=(0, 0, -0.5))
    blob = g.blob(boolean(g, 0, body, notch))
    _, plain = write(tmp_path, blob)
    want = native_mesh(tmp_path, plain)
    stats, data = write(tmp_path, blob, MIRRORS[mirror])
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    assert b"BOOLEAN_RESULT" in data and data.count(b"EXTRUDED_AREA_SOLID(") == 2
    mesh = native_mesh(tmp_path, data)
    assert mesh_volume(mesh) > 0
    assert mesh_volume(mesh) == pytest.approx(mesh_volume(want), rel=1e-5)
    assert np.allclose(extents(mesh), extents(placed(want.reshape(-1, 3), MIRRORS[mirror])), atol=1e-5)


@mirrored
def test_mirrored_swept_section(mirror, tmp_path):
    a = np.linspace(0, 1.2, 24)
    at = np.c_[9 * np.cos(a), 9 * np.sin(a), 0 * a]
    x, y = np.c_[np.cos(a), np.sin(a), 0 * a], np.tile([0.0, 0, 1], (24, 1))
    g = Ngeom()
    blob = g.blob(g.sweep(g.profile([g.poly_bound(ANGLE)]), at, x, y))
    stats, data = write(tmp_path, blob, MIRRORS[mirror])
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    solid = occ_solid(data)
    assert cad.volume(solid) == pytest.approx(1.2 * (9 * AREA_ANGLE + first_moment(ANGLE)), rel=1e-6)
    ends = [at[j] + u * x[j] + v * y[j] for j in (0, -1) for u, v in ANGLE]
    assert_corners(solid, placed(ends, MIRRORS[mirror]))


def test_mirrored_swept_disk_and_sphere(tmp_path):
    path = [(0, 0, 0), (3, 0, 0), (3, 2, 0)]
    g = Ngeom()
    disk = g.blob(g.sweep(g.profile([g.circle_bound(0.25)]), path, [(0, 1, 0)] * 3, [(0, 0, 1)] * 3))
    m = MIRRORS["x"]
    _, data = write(tmp_path, disk, m)
    directrix, radius = re.search(rb"SWEPT_DISK_SOLID\('[^']*',#\d+,([^,]+),([^,]+)", data).groups()
    assert float(directrix) == 0.25 and radius == b"$"
    points = re.findall(rb"CARTESIAN_POINT\('',\(([^()]*)\)\)", data)
    points = np.array([[float(v) for v in p.split(b",")] for p in points if p.count(b",") == 2])
    assert np.allclose(points[-3:], placed(path, m), atol=1e-6)

    g = Ngeom()
    ball = g.blob(g.add(SPHERE_SOLID, struct.pack("<id", g.placement3((1, 2, 3)), 0.5)))
    stats, data = write(tmp_path, ball, m)
    assert stats["solids_out"] == 1 and b"SPHERE('',0.5," in data
    stats, data = write(tmp_path, ball, SHEAR)
    assert stats["solids_out"] == 0 and stats["drop_reasons"] == {"sphere:non-uniform-placement": 1}


# A body with one curved side, a parabola's arc over the chord (-1, 0)..(1, 0) in the yz plane, extruded
# along x: its curved face is a SURFACE_OF_LINEAR_EXTRUSION.
HEIGHT, LENGTH = 0.8, 3.0
VAULT = LENGTH * 2 * HEIGHT * 2 / 3


def vault(g, only_curved=False):
    def corner(k, end):
        return (LENGTH * end, (-1.0, 1.0)[k], 0.0)

    def arc(end):
        control = [corner(0, end), (LENGTH * end, 0.0, 2 * HEIGHT), corner(1, end)]
        flat = [v for p in control for v in p]
        return g.add(BSPLINE_CURVE, struct.pack("<iiii9di2d2ii", 2, 0, 0, 3, *flat, 2, 0.0, 1.0, 3, 3, 0))

    arcs = [arc(0), arc(1)]
    curved = [g.add(EDGE_CURVE, struct.pack("<6dii", *corner(0, e), *corner(1, e), arcs[e], 1)) for e in (0, 1)]
    chord = [g.add(EDGE_CURVE, struct.pack("<6dii", *corner(0, e), *corner(1, e), -1, 1)) for e in (0, 1)]
    along = [g.add(EDGE_CURVE, struct.pack("<6dii", *corner(k, 0), *corner(k, 1), -1, 1)) for k in (0, 1)]

    def face(surface, sense, *edges):
        oriented = [g.add(ORIENTED_EDGE, struct.pack("<iiiidd", e, d, 0, 0, 0.0, 0.0)) for e, d in edges]
        loop = g.add(EDGE_LOOP, struct.pack(f"<i{len(edges)}i", len(edges), *oriented))
        bound = g.add(FACE_BOUND, struct.pack("<ii", loop, 1))
        return g.add(FACE_SURFACE, struct.pack("<iiii", surface, sense, 1, bound))

    def plane(at, normal, ref):
        return g.add(PLANE, struct.pack("<i", g.placement3(at, normal, ref)))

    side = g.add(SURF_LIN_EXTRUSION, struct.pack("<ii4d", arcs[0], -1, 1.0, 0.0, 0.0, LENGTH))
    # the arc runs along +y and the surface along +x, so the surface's own normal, y cross x, is -z: inwards
    faces = [face(side, 0, (curved[0], 0), (along[0], 1), (curved[1], 1), (along[1], 0))]
    if not only_curved:
        faces += [
            face(
                plane((0, 0, 0), (0, 0, -1), (1, 0, 0)), 1, (chord[0], 1), (along[1], 1), (chord[1], 0), (along[0], 0)
            ),
            face(plane((0, 0, 0), (-1, 0, 0), (0, 1, 0)), 1, (curved[0], 1), (chord[0], 0)),
            face(plane((LENGTH, 0, 0), (1, 0, 0), (0, 1, 0)), 1, (chord[1], 1), (curved[1], 0)),
        ]
    return g.add(CONNECTED_FACE_SET, struct.pack(f"<i{len(faces)}i", len(faces), *faces))


@pytest.mark.parametrize("mirror", [None, *MIRRORS])
def test_mirrored_body_with_an_extruded_side(mirror, tmp_path):
    g = Ngeom()
    blob = g.blob(vault(g))
    stats, data = write(tmp_path, blob, *([MIRRORS[mirror]] if mirror else []))
    assert (stats["solids_out"], stats["faces_out"], stats["drop_reasons"]) == (1, 4, {})
    solid = occ_shell(data)
    assert cad.volume(solid) == pytest.approx(VAULT, rel=1e-6)
    corners = [(x, y, 0) for x in (0, LENGTH) for y in (-1, 1)]
    assert_corners(solid, placed(corners, MIRRORS[mirror]) if mirror else corners)
    assert native_volume(tmp_path, data, step=2.0) == pytest.approx(VAULT, rel=5e-3)  # its splines are sampled


def analytic_bodies():
    def turned(shape, m):
        return cad.transform(shape, [float(v) for v in m[:3].reshape(-1)])

    lying = turned(cad.make_cylinder(0.4, 6.0), affine([[0, 0, 1], [1, 0, 0], [0, 1, 0]], (-1, 0.2, 0.9)))
    rings = [[(r * math.cos(a), r * math.sin(a), z) for a in (0.0, 2.0, 3.5)] for r, z in ((1, 0), (0.6, 2))]
    twisted = [rings[0], [(0.5 * x - 0.4 * y, 0.4 * x + 0.5 * y, z) for x, y, z in rings[1]]]
    outline = [(1, 0), (2, 0), (1.5, 1), (1, 1)]
    outline = [[0.0, *a, 0.0, *b, 0.0] for a, b in pairwise(outline)]
    outline.append([1.0, 1, 1, 0, 1.45, 0.5, 0, 1, 0, 0])  # an arc back to the start
    return {
        "cone and torus": cad.build_revolved_area_solid(
            outline, [], (0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 0, 0), (0, 1, 0), 100.0, True
        ),
        "bored cylinder": cad.boolean("DIFFERENCE", cad.make_cylinder(1.0, 2.0), lying),
        "cut sphere": cad.boolean("DIFFERENCE", cad.make_sphere(1.0), cad.make_box(3.0, 1.0, 0.7)),
        "twisted loft": cad.loft_profiles(twisted),
    }


@pytest.mark.parametrize("mirror", ["x", "all"])
@pytest.mark.parametrize("body", ["cone and torus", "bored cylinder", "cut sphere", "twisted loft"])
def test_mirrored_analytic_faces(body, mirror, tmp_path):
    shape = analytic_bodies()[body]
    source = tmp_path / "source.stp"
    cad.write_step([shape], ["body"], [(0.5, 0.5, 0.5)], str(source))
    blob, _ = cad.stream_step_to_ngeom(str(source))
    volumes = []
    for m in (np.eye(4), MIRRORS[mirror]):
        stats, data = write(tmp_path, bytes(blob), m)
        assert (stats["solids_out"], stats["faces_dropped"], stats["drop_reasons"]) == (1, 0, {})
        assert {
            "cone and torus": b"CONICAL_SURFACE" in data and b"TOROIDAL_SURFACE" in data,
            "bored cylinder": b"CYLINDRICAL_SURFACE" in data and b"B_SPLINE_CURVE" in data,
            "cut sphere": b"SPHERICAL_SURFACE" in data,
            "twisted loft": b"B_SPLINE_SURFACE" in data,
        }[body]
        volumes.append((cad.volume(occ_shell(data)), native_volume(tmp_path, data)))
        solid = occ_shell(data)
    want = abs(cad.volume(shape))
    assert volumes[0][0] == pytest.approx(want, rel=1e-5) and volumes[1][0] == pytest.approx(want, rel=1e-5)
    # two coarse meshes, whose facets need not fall in the same places
    assert volumes[1][1] == pytest.approx(volumes[0][1], rel=1e-2) and volumes[1][1] > 0
    assert_corners(solid, placed(cad.vertex_points(shape), MIRRORS[mirror]))


# -- placements that are no rotation, mirror or not ------------------------------------------------------


def test_sheared_extrusion(tmp_path):
    g = Ngeom()
    stats, data = write(tmp_path, g.blob(extrusion(g, [ANGLE], depth=2)), SHEAR)
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    solid = occ_solid(data)
    assert cad.volume(solid) == pytest.approx(2 * AREA_ANGLE * 0.8, rel=1e-6)
    assert_corners(solid, placed(prism_corners(ANGLE, 2), SHEAR))


def test_stretch_across_an_inclined_side(tmp_path):
    triangle = [(0, 0), (2, 0), (0, 1)]
    g = Ngeom()
    blob = g.blob(extrusion(g, [triangle], depth=1, axis=(0, 1, 0), ref=(1, 0, 0)))
    _, data = write(tmp_path, blob, STRETCH)
    solid = occ_solid(data)
    assert cad.volume(solid) == pytest.approx(2.0, rel=1e-6)
    assert_corners(solid, placed([(x, z, -y) for z in (0, 1) for x, y in triangle], STRETCH))


def test_scaled_and_sheared_revolve(tmp_path):
    g = Ngeom()
    blob = g.blob(revolve(g, [OUTER], 1.0))
    stats, data = write(tmp_path, blob, affine(-2.0 * TURN, (1, 2, 3)))
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    assert cad.volume(revolved_solid(tmp_path, data)) == pytest.approx(8 * first_moment(OUTER), rel=1e-6)
    stats, data = write(tmp_path, blob, SHEAR, SHEAR)  # the reason once, not for each placement
    assert (stats["solids_out"], stats["solids_skipped"]) == (0, 1)
    assert stats["drop_reasons"] == {"revolve:non-uniform-placement": 1}


def test_sheared_boolean_takes_faces(tmp_path):
    g = Ngeom()
    blob = g.blob(boolean(g, 0, extrusion(g, [ANGLE], depth=2), extrusion(g, [rectangle(2, -1, 4, 1)], depth=1)))
    stats, data = write(tmp_path, blob, SHEAR)
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    assert native_volume(tmp_path, data) == pytest.approx(0.8 * (2 * AREA_ANGLE - 0.5), rel=1e-5)


def test_cylinder_under_a_stretch_and_a_shear(tmp_path):
    source = tmp_path / "source.stp"
    cad.write_step([cad.make_cylinder(1.0, 2.0)], ["body"], [(0.5, 0.5, 0.5)], str(source))
    blob = bytes(cad.stream_step_to_ngeom(str(source))[0])
    stats, data = write(tmp_path, blob, STRETCH)  # along the axis: a longer cylinder
    assert stats["solids_out"] == 1
    assert cad.volume(occ_shell(data)) == pytest.approx(4 * math.pi, rel=1e-6)
    stats, data = write(tmp_path, blob, affine(-3 * np.eye(3)))
    assert cad.volume(occ_shell(data)) == pytest.approx(27 * 2 * math.pi, rel=1e-6)
    stats, data = write(tmp_path, blob, SHEAR)  # an elliptic cylinder, which has no entity
    assert stats["solids_out"] == 0 and stats["drop_reasons"] == {"brep:non-uniform-placement": 1}


# -- extrusion directions --------------------------------------------------------------------------------


def extruded_surfaces(tmp_path, data):
    """(direction, depth) of every extruded surface that the native reader finds."""
    found = [struct.unpack("<ii4d", p) for t, p in records(tmp_path, data) if t == SURF_LIN_EXTRUSION]
    return [(tuple(f[2:5]), f[5]) for f in found]


def with_direction(data):
    """The file as it used to be written: the surface refers to the DIRECTION itself."""
    axis = dict(re.findall(rb"#(\d+)=VECTOR\('',#(\d+),", data))
    out = re.sub(rb"(SURFACE_OF_LINEAR_EXTRUSION\('',#\d+,#)(\d+)", lambda m: m.group(1) + axis[m.group(2)], data)
    assert out != data
    return out


@pytest.mark.parametrize("form", ["vector", "direction"])
def test_surface_extruded_along_x(form, tmp_path):
    g = Ngeom()
    stats, data = write(tmp_path, g.blob(vault(g, only_curved=True)))
    assert (stats["faces_out"], stats["faces_dropped"]) == (1, 0)
    ((ref,),) = [re.findall(rb"SURFACE_OF_LINEAR_EXTRUSION\('',#\d+,#(\d+)\)", data)]
    assert b"#" + ref + b"=VECTOR(" in data
    slope = 2 * HEIGHT  # the parabola z = HEIGHT (1 - y^2) has this slope at y = 1
    arc = math.sqrt(1 + slope**2) + math.asinh(slope) / slope
    if form == "vector":
        assert cad.area(occ_shell(data)) == pytest.approx(LENGTH * arc, rel=1e-6)
    else:
        data = with_direction(data)
    assert extruded_surfaces(tmp_path, data) == [((1, 0, 0), LENGTH if form == "vector" else 1.0)]
    mesh = native_mesh(tmp_path, data, step=2.0)
    assert mesh_area(mesh) == pytest.approx(LENGTH * arc, rel=1e-3)
    assert np.allclose(extents(mesh), [(0, -1, 0), (LENGTH, 1, HEIGHT)], atol=1e-3)


def test_an_unreadable_direction_drops_the_face_and_counts_it(tmp_path):
    g = Ngeom()
    _, data = write(tmp_path, g.blob(vault(g)))
    broken = re.sub(rb"(SURFACE_OF_LINEAR_EXTRUSION\('',#\d+,#)\d+", rb"\g<1>999999", data)
    assert extruded_surfaces(tmp_path, broken) == []
    source, out = tmp_path / "broken.stp", tmp_path / "out.stp"
    source.write_bytes(broken)
    stats = cad.stream_step_to_step(str(source), str(out), num_threads=1)
    assert (stats["faces_in"], stats["faces_out"]) == (4, 3)
    assert stats["drop_reasons"] == {"surface:null": 1}


# -- whole files -----------------------------------------------------------------------------------------

IFC = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');
FILE_NAME('','',(''),(''),'test','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCDIRECTION((0.,0.,1.));
#3=IFCDIRECTION((1.,0.,0.));
#4=IFCAXIS2PLACEMENT3D(#1,#2,#3);
#5=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#4,$);
#6=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#7=IFCUNITASSIGNMENT((#6));
#8=IFCPROJECT('0000000000000000000001',$,'p',$,$,$,$,(#5),#7);
#9=IFCLOCALPLACEMENT($,#4);
{points}
#30=IFCPOLYLINE(({refs}));
#31=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#30);
{solid}
#41=IFCSHAPEREPRESENTATION(#5,'Body','SweptSolid',(#40));
#42=IFCREPRESENTATIONMAP(#4,#41);
#43=IFCDIRECTION((-1.,0.,0.));
#44=IFCDIRECTION((0.,1.,0.));
#45=IFCCARTESIANPOINT((10.,0.,0.));
#46=IFCCARTESIANTRANSFORMATIONOPERATOR3D(#43,#44,#45,1.,#2);
#47=IFCMAPPEDITEM(#42,#46);
#48=IFCSHAPEREPRESENTATION(#5,'Body','MappedRepresentation',(#47));
#49=IFCPRODUCTDEFINITIONSHAPE($,$,(#48));
#50=IFCBUILDINGELEMENTPROXY('0000000000000000000002',$,'a',$,$,#9,#49,$,$);
ENDSEC;
END-ISO-10303-21;
"""


@pytest.mark.parametrize("kind", ["extrusion", "revolve"])
def test_mirrored_mapped_item(kind, tmp_path):
    points = "\n".join(f"#{10 + i}=IFCCARTESIANPOINT(({x:.3f},{y:.3f}));" for i, (x, y) in enumerate(ANGLE))
    refs = ",".join(f"#{10 + i % len(ANGLE)}" for i in range(len(ANGLE) + 1))
    solid = {
        "extrusion": "#40=IFCEXTRUDEDAREASOLID(#31,#4,#2,2.);",
        "revolve": "#38=IFCDIRECTION((0.,1.,0.));\n#39=IFCAXIS1PLACEMENT(#1,#38);\n"
        "#40=IFCREVOLVEDAREASOLID(#31,#4,#39,1.);",
    }[kind]
    source, out = tmp_path / "in.ifc", tmp_path / "out.stp"
    source.write_text(IFC.format(points=points, refs=refs, solid=solid))
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    mirror = affine(np.diag([-1.0, 1, 1]), (10, 0, 0))
    if kind == "extrusion":
        back, want = occ_solid(out.read_bytes()), 2 * AREA_ANGLE
        assert_corners(back, placed(prism_corners(ANGLE, 2), mirror))
    else:
        back, want = revolved_solid(tmp_path, out.read_bytes()), first_moment(ANGLE)
        end = [(x * math.cos(1), y, -x * math.sin(1)) for x, y in ANGLE]
        assert_corners(back, placed(prism_corners(ANGLE, 0)[: len(ANGLE)] + end, mirror))
    assert cad.volume(back) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("writer", ["stream_step_to_step", "step_parity"])
def test_step_to_step_counts_a_solid_it_skips(writer, tmp_path):
    g = Ngeom()  # sheared, its operands are written as faces, which this writer's booleans don't take
    blob = g.blob(boolean(g, 0, extrusion(g, [ANGLE]), extrusion(g, [rectangle(2, -1, 4, 1)])))
    _, data = write(tmp_path, blob, SHEAR)
    source = tmp_path / "in.stp"
    source.write_bytes(data)
    if writer == "step_parity":
        stats = cad.step_parity(str(source), num_threads=1)["step"]
    else:
        stats = cad.stream_step_to_step(str(source), str(tmp_path / "again.stp"), num_threads=1)
    assert stats["solids_out"] == 0 and stats["drop_reasons"] == {"boolean:operand-not-written": 1}
