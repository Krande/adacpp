"""The NGEOM stream tracks mesh the solid they are given, wherever it is and whatever the track.

Three defects a surface-by-surface comparison against the exact B-rep found, each pinned here with
the measures it was found by -- area, volume, how far a vertex sits off the solid's surface, and
whether the mesh closes -- on solids whose exact measures are known in closed form:

* far from the origin, the libtess2/cdt tracks lost precision in a mesh boolean: the operands
  reached it as float32 world coordinates, and its tolerance grows with the largest coordinate.
  A rounded hollow section cut by a plane came back 0.7 mm off its faces a few hundred metres out,
  and +22% in volume with its fillets gone a few kilometres out. Each root is now meshed about a
  local origin, so the far mesh is the near mesh moved, up to float32 rounding of the output;
* a hollow section's end cap did not share its boundary with the walls (a T-junction where a
  chord point of the outer fillet lies on the line of an inner wall), so the solid did not close;
* the occ / cgal tracks meshed curved surfaces and holes from a fixed 0.5 rad and a minimum
  segment length tied to the linear deflection: a 300 mm tube was a pentagon.

The geometry is written straight to an NGEOM buffer (the wire format adapy serializes to), so the
test needs nothing but adacpp. Profiles are polygons, as adapy sends a filleted section, so the
exact solid is the polygonal prism and the closed-form measures are exact for it.
"""

import math
import struct

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")

# NGEOM record tags (src/geom/neutral/ngeom_decode.h)
PLACEMENT3, CIRCLE, PLANE = 1, 20, 40
EXTRUDED_AREA_SOLID, BOOLEAN_RESULT = 50, 52
EDGE_CURVE, ORIENTED_EDGE, EDGE_LOOP, POLY_LOOP, FACE_BOUND, FACE_SURFACE = 60, 61, 62, 63, 64, 65

ANGULAR_DEG = 10.0
DEFLECTION = 2.0  # adapy's stream default: the angle governs, as it does on the default track
OFFSETS = {"near": (0.0, 0.0, 0.0), "500m": (280.0, 100.0, 517.0), "5km": (2800.0, 1000.0, 5170.0)}
FAR = ("500m", "5km")


def _tracks() -> set[str]:
    return {t["name"] for t in cad.tess_tracks()}


# ---------------------------------------------------------------------------------------------
# a minimal NGEOM writer


class Ngeom:
    def __init__(self):
        self.recs: list[bytes] = []

    def add(self, tag: int, payload: bytes) -> int:
        self.recs.append(struct.pack("<ii", tag, len(payload)) + payload)
        return len(self.recs) - 1

    def placement3(self, loc, axis=(0, 0, 1), ref=(1, 0, 0)) -> int:
        return self.add(PLACEMENT3, struct.pack("<9d", *loc, *axis, *ref))

    def poly_bound(self, pts2d, outer=True) -> int:
        loop = self.add(
            POLY_LOOP, struct.pack("<i", len(pts2d)) + b"".join(struct.pack("<3d", x, y, 0.0) for x, y in pts2d)
        )
        return self.add(FACE_BOUND, struct.pack("<ii", loop, 1 if outer else 0))

    def circle_bound(self, r, outer=True) -> int:
        """A full circle about the local origin as one closed conic edge (adapy's encoding):
        counter-clockwise for the outline, clockwise for a hole."""
        circ = self.add(CIRCLE, struct.pack("<id", self.placement3((0, 0, 0)), r))
        edge = self.add(EDGE_CURVE, struct.pack("<3d3dii", r, 0, 0, r, 0, 0, circ, 1))
        oedge = self.add(ORIENTED_EDGE, struct.pack("<iiiidd", edge, 1 if outer else 0, 0, 1, 0.0, 2 * math.pi))
        loop = self.add(EDGE_LOOP, struct.pack("<ii", 1, oedge))
        return self.add(FACE_BOUND, struct.pack("<ii", loop, 1 if outer else 0))

    def profile(self, bounds) -> int:
        plane = self.add(PLANE, struct.pack("<i", self.placement3((0, 0, 0))))
        return self.add(
            FACE_SURFACE, struct.pack("<iii", plane, 1, len(bounds)) + struct.pack(f"<{len(bounds)}i", *bounds)
        )

    def extrusion(self, profile, loc, axis, ref, depth) -> int:
        pl = self.placement3(loc, axis, ref)
        return self.add(EXTRUDED_AREA_SOLID, struct.pack("<ii3dd", profile, pl, 0.0, 0.0, 1.0, depth))

    def difference(self, a, b) -> int:
        return self.add(BOOLEAN_RESULT, struct.pack("<iii", 0, a, b))

    def blob(self, root: int, root_id: str = "solid") -> bytes:
        rid = root_id.encode()
        out = b"ADANGEOM" + struct.pack("<ii", 1, len(self.recs)) + b"".join(self.recs)
        return out + struct.pack("<i", 1) + struct.pack("<ii", root, len(rid)) + rid


# ---------------------------------------------------------------------------------------------
# geometry


def rounded_rect(w, h, r, step_deg=ANGULAR_DEG):
    """Counter-clockwise polygon of a w x h rectangle with corner radius r, each corner sampled
    every step_deg degrees (the way adapy hands a filleted section to the stream kernel)."""
    n = max(1, round(90.0 / step_deg))
    pts = []
    for cx, cy, a0 in (
        (w / 2 - r, h / 2 - r, 0),
        (-w / 2 + r, h / 2 - r, 90),
        (-w / 2 + r, -h / 2 + r, 180),
        (w / 2 - r, -h / 2 + r, 270),
    ):
        for k in range(n + 1):
            a = math.radians(a0 + 90.0 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def shoelace(pts) -> float:
    p = np.asarray(pts, dtype=float)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def perimeter(pts) -> float:
    p = np.asarray(pts, dtype=float)
    return float(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1).sum())


def frame(axis, ref):
    """(x, y, z) of an Axis2Placement3D, as the decoder builds it (y = z x x)."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.asarray(ref, float) - np.dot(ref, z) * z
    x /= np.linalg.norm(x)
    return x, np.cross(z, x), z


# A rounded hollow section, member axis inclined; its local x/y/z is the section x/y and the axis.
AXIS, REF = (0.0, 0.6, -0.8), (-1.0, 0.0, 0.0)
RHS_OUTER = rounded_rect(0.2, 0.2, 0.015)
RHS_INNER = rounded_rect(0.18, 0.18, 0.005)
LENGTH = 1.3
# The end cut: the plane z = C + A x + B y of the member's local frame (material below it kept).
CUT_C, CUT_A, CUT_B = 1.0, 0.35, -0.6


def rhs_member(offset, cut: bool) -> bytes:
    g = Ngeom()
    prof = g.profile([g.poly_bound(RHS_OUTER), g.poly_bound(RHS_INNER[::-1], outer=False)])
    beam = g.extrusion(prof, offset, AXIS, REF, LENGTH)
    if not cut:
        return g.blob(beam)
    x, y, z = frame(AXIS, REF)
    n_local = np.array([-CUT_A, -CUT_B, 1.0])
    n_local /= np.linalg.norm(n_local)
    on_plane = np.asarray(offset) + CUT_C * z  # the plane's point on the member axis
    n_world = n_local[0] * x + n_local[1] * y + n_local[2] * z
    ref = np.cross(n_world, x)  # any direction in the plane
    box = g.profile([g.poly_bound([(-1, -1), (1, -1), (1, 1), (-1, 1)])])
    cutter = g.extrusion(box, tuple(on_plane), tuple(n_world), tuple(ref), 2.0)
    return g.blob(g.difference(beam, cutter))


def rhs_exact(cut: bool):
    """(area, volume) of the polygonal hollow prism, cut or not. The section is symmetric, so an
    oblique cut through the axis at height C keeps volume = A*C and the wall area = P*C."""
    a = shoelace(RHS_OUTER) - shoelace(RHS_INNER)
    p = perimeter(RHS_OUTER) + perimeter(RHS_INNER)
    if not cut:
        return 2 * a + p * LENGTH, a * LENGTH
    return a + a * math.sqrt(1 + CUT_A**2 + CUT_B**2) + p * CUT_C, a * CUT_C


# ---------------------------------------------------------------------------------------------
# mesh measures


def mesh(blob, pipeline):
    return mesh_at(blob, pipeline, ANGULAR_DEG)


def mesh_at(blob, pipeline, angular_deg):
    m = cad.tessellate_stream(blob, pipeline=pipeline, deflection=DEFLECTION, angular_deg=angular_deg)
    p = np.asarray(m.positions, dtype=np.float32).astype(np.float64).reshape(-1, 3)
    t = np.asarray(m.indices, dtype=np.int64).reshape(-1, 3)
    assert len(t), f"{pipeline}: no triangles"
    return p, t


def area_volume(p, t):
    tri = p[t]
    c = p.mean(axis=0)
    vol = float(np.einsum("ij,ij->i", tri[:, 0] - c, np.cross(tri[:, 1] - c, tri[:, 2] - c)).sum() / 6.0)
    area = float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
    return area, vol


def open_edges(p, t) -> tuple[int, int]:
    """(boundary, non-manifold) edge counts, vertices welded by exact position."""
    _u, vid = np.unique(p, axis=0, return_inverse=True)
    w = vid.reshape(-1)[t]
    w = w[(w[:, 0] != w[:, 1]) & (w[:, 1] != w[:, 2]) & (w[:, 2] != w[:, 0])]
    e = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), axis=1)
    _e, n = np.unique(e, axis=0, return_counts=True)
    return int((n == 1).sum()), int((n > 2).sum())


def seg_dist(q, poly):
    """Distance of 2D points q (n, 2) to a closed polygon's edges."""
    a = np.asarray(poly, float)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    tt = np.clip(np.einsum("nkj,kj->nk", q[:, None, :] - a[None], ab) / np.einsum("kj,kj->k", ab, ab), 0, 1)
    d = q[:, None, :] - (a[None] + tt[..., None] * ab[None])
    return np.linalg.norm(d, axis=2).min(axis=1)


def rhs_off_surface(p, offset, cut: bool) -> float:
    """Largest distance of a mesh vertex from the exact solid's surface (member's local frame)."""
    x, y, z = frame(AXIS, REF)
    rel = p - np.asarray(offset)
    loc = np.stack([rel @ x, rel @ y, rel @ z], axis=1)
    d = np.minimum(seg_dist(loc[:, :2], RHS_OUTER), seg_dist(loc[:, :2], RHS_INNER))
    d = np.minimum(d, np.abs(loc[:, 2]))  # start cap
    if cut:
        n = np.array([-CUT_A, -CUT_B, 1.0])
        d = np.minimum(d, np.abs(loc @ n - CUT_C) / np.linalg.norm(n))
    else:
        d = np.minimum(d, np.abs(loc[:, 2] - LENGTH))
    return float(d.max())


def ulp32(offset) -> float:
    """float32 spacing at the solid's distance from the origin (the output positions are float32)."""
    return float(np.spacing(np.float32(max(abs(c) for c in offset) + 1.0)))


# ---------------------------------------------------------------------------------------------
# 1. far from the origin (libtess2 / cdt)

NEUTRAL = [t for t in ("libtess2", "cdt") if t in _tracks()]


@pytest.mark.parametrize("pipeline", NEUTRAL)
@pytest.mark.parametrize("where", list(OFFSETS))
@pytest.mark.parametrize("cut", [False, True], ids=["prism", "cut"])
def test_rounded_hollow_member_is_exact_near_and_far(pipeline, where, cut):
    off = OFFSETS[where]
    p, t = mesh(rhs_member(off, cut), pipeline)
    area, vol = area_volume(p - np.asarray(off), t)
    exact_area, exact_vol = rhs_exact(cut)
    # float32 output: a vertex is within half a spacing per coordinate of its true place
    noise = math.sqrt(3) * 0.5 * ulp32(off)
    assert rhs_off_surface(p, off, cut) <= max(1e-6, 1.01 * noise)
    assert open_edges(p, t) == (0, 0), "the solid must close"
    if where == "near":
        assert area == pytest.approx(exact_area, rel=1e-5)
        assert vol == pytest.approx(exact_vol, rel=1e-5)
    else:
        # all the far mesh may lose is that float32 noise, over the whole surface
        assert abs(vol - exact_vol) <= exact_area * noise


@pytest.mark.parametrize("pipeline", NEUTRAL)
@pytest.mark.parametrize("where", FAR)
@pytest.mark.parametrize("cut", [False, True], ids=["prism", "cut"])
def test_far_mesh_is_the_near_mesh_moved(pipeline, where, cut):
    """Every far vertex, moved back, is a near vertex up to float32 rounding, and vice versa."""
    near_p, near_t = mesh(rhs_member(OFFSETS["near"], cut), pipeline)
    off = OFFSETS[where]
    far_p, far_t = mesh(rhs_member(off, cut), pipeline)
    assert len(far_t) == len(near_t)
    back = far_p - np.asarray(off)
    d = np.linalg.norm(back[:, None, :] - near_p[None, :, :], axis=2)
    tol = math.sqrt(3) * ulp32(off)
    assert d.min(axis=1).max() <= tol
    assert d.min(axis=0).max() <= tol


# ---------------------------------------------------------------------------------------------
# 2. a hollow section's caps share their boundary with the walls (libtess2 / cdt)


@pytest.mark.parametrize("pipeline", NEUTRAL)
def test_hollow_cap_shares_the_wall_boundary(pipeline):
    """80 mm outline with 10 mm fillets around a 70 mm void with 5 mm fillets, both sampled every
    10 degrees: the outer fillet's 60-degree point lies on the line of the void's flat wall. The
    cap used to run one edge along that line past the wall's two tangent points (a T-junction)."""
    outer, inner = rounded_rect(0.08, 0.08, 0.01), rounded_rect(0.07, 0.07, 0.005)
    g = Ngeom()
    prof = g.profile([g.poly_bound(outer), g.poly_bound(inner[::-1], outer=False)])
    p, t = mesh(g.blob(g.extrusion(prof, (0, 0, 0), (1, 0, 0), (0, 1, 0), 2.0)), pipeline)
    assert open_edges(p, t) == (0, 0)
    a = shoelace(outer) - shoelace(inner)
    area, vol = area_volume(p, t)
    assert vol == pytest.approx(a * 2.0, rel=1e-6)
    assert area == pytest.approx(2 * a + 2.0 * (perimeter(outer) + perimeter(inner)), rel=1e-6)
    # every cap vertex is a profile vertex: no intersection or Steiner points
    ring = np.asarray(outer + inner)
    cap = np.unique(p[np.abs(p[:, 0]) < 1e-12][:, 1:], axis=0)  # (welded copies split at the crease)
    assert len(cap) == len(ring)
    assert np.linalg.norm(cap[:, None] - ring[None], axis=2).min(axis=1).max() < 1e-8


# ---------------------------------------------------------------------------------------------
# 3. the occ / cgal tracks honour the angular step


TAXONOMY = [t for t in ("occ", "cgal") if t in _tracks()]
# A polygon of step a under-measures a circle's area by 1 - sin(a)/a, its perimeter by
# 1 - sin(a/2)/(a/2); allow half as much again for the facet layout.
_A = math.radians(ANGULAR_DEG)
AREA_LOSS = 1.5 * (1 - math.sin(_A) / _A)
PERIM_LOSS = 1.5 * (1 - math.sin(_A / 2) / (_A / 2))


def tube_blob(ro=0.15, ri=0.14, length=3.0) -> bytes:
    g = Ngeom()
    prof = g.profile([g.circle_bound(ro), g.circle_bound(ri, outer=False)])
    return g.blob(g.extrusion(prof, (0, 0, 0), (1, 0, 0), (0, 1, 0), length))


@pytest.mark.parametrize("pipeline", TAXONOMY)
def test_taxonomy_tube_honours_the_angle(pipeline):
    ro, ri, length = 0.15, 0.14, 3.0
    p, t = mesh(tube_blob(ro, ri, length), pipeline)
    area, vol = area_volume(p, t)
    exact_vol = math.pi * (ro**2 - ri**2) * length
    exact_area = 2 * math.pi * (ro + ri) * length + 2 * math.pi * (ro**2 - ri**2)
    assert -AREA_LOSS <= (vol - exact_vol) / exact_vol <= 1e-6
    assert -max(AREA_LOSS, PERIM_LOSS) <= (area - exact_area) / exact_area <= 1e-6
    # every vertex lies on one of the two circles
    r = np.linalg.norm(p[:, 1:], axis=1)
    assert np.minimum(np.abs(r - ro), np.abs(r - ri)).max() <= 1e-6
    # and a finer angle is a finer mesh
    _p5, t5 = mesh_at(tube_blob(ro, ri, length), pipeline, 5.0)
    assert len(t5) > len(t)


@pytest.mark.parametrize("pipeline", TAXONOMY)
def test_taxonomy_hole_honours_the_angle(pipeline):
    """A 1 m box with a 0.2 m radius bore through it (an OCC boolean on both taxonomy tracks)."""
    g = Ngeom()
    box = g.extrusion(g.profile([g.poly_bound([(0, 0), (1, 0), (1, 1), (0, 1)])]), (0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0)
    bore = g.extrusion(g.profile([g.circle_bound(0.2)]), (0.5, 0.5, -0.1), (0, 0, 1), (1, 0, 0), 1.2)
    p, t = mesh(g.blob(g.difference(box, bore)), pipeline)
    area, vol = area_volume(p, t)
    hole = math.pi * 0.2**2
    exact_vol = 1.0 - hole
    exact_area = 6.0 - 2 * hole + 2 * math.pi * 0.2 * 1.0
    assert abs(vol - exact_vol) <= AREA_LOSS * hole + 1e-6
    assert abs(area - exact_area) <= AREA_LOSS * 2 * hole + PERIM_LOSS * 2 * math.pi * 0.2 + 1e-6
