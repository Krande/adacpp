"""Faces swept from a chain of curves, and from profiles with coordinates too large to compute with.

A swept face finds the place of each outline point on its profile. In a chain every curve has an equal part of
the chain's range, and has to be gone through over its own range (a circle's ends at 2 pi, a B-spline's where its
knots do), from its end to its start where its sense is the other way.
"""

import math
import os
import struct
import subprocess
import sys
import time
from itertools import pairwise

import numpy as np
import pytest
from ngeom_blob import (
    CIRCLE,
    FACE_BOUND,
    FACE_SURFACE,
    PLACEMENT1,
    POLY_LOOP,
    Ngeom,
)

cad = pytest.importorskip("adacpp.cad")

POLYLINE, COMPOSITE_CURVE, BSPLINE_CURVE, TRIMMED_CURVE = 11, 14, 22, 24
EXTRUSION_SURFACE, REVOLUTION_SURFACE = 46, 47
START, QUARTER = 0.5, math.pi / 2  # the part of the circle in use: away from where the circle closes


def points(pts) -> bytes:
    return struct.pack("<i", len(pts)) + b"".join(struct.pack("<3d", *p) for p in pts)


def polyline(g, pts) -> int:
    return g.add(POLYLINE, points(pts))


def chain(g, *curves) -> int:
    """Of (curve, same_sense)."""
    return g.add(COMPOSITE_CURVE, struct.pack("<i", len(curves)) + b"".join(struct.pack("<ii", *c) for c in curves))


def arc(g, circle, a, b) -> int:
    return g.add(TRIMMED_CURVE, struct.pack("<iddii", circle, a, b, 1, 0))


def swept_face(g, curve, turned, outline, direction=(0.0, 0.0, 1.0), depth=2.0, same_sense=1) -> bytes:
    if turned:
        axis = g.add(PLACEMENT1, struct.pack("<6d", 0, 0, 0, *direction))
        surface = g.add(REVOLUTION_SURFACE, struct.pack("<iii", curve, axis, -1))
    else:
        surface = g.add(EXTRUSION_SURFACE, struct.pack("<ii4d", curve, g.placement3(), *direction, depth))
    bound = g.add(FACE_BOUND, struct.pack("<ii", g.add(POLY_LOOP, points(outline)), 1))
    return g.blob(g.add(FACE_SURFACE, struct.pack("<4i", surface, same_sense, 1, bound)))


def mesh(blob, pipeline, deflection=0.002):
    m = cad.tessellate_stream(blob, pipeline=pipeline, deflection=deflection, angular_deg=8.0)
    p = np.asarray(m.positions, float).reshape(-1, 3)
    return p, np.asarray(m.normals, float).reshape(-1, 3), np.asarray(m.indices).reshape(-1, 3)


def area(p, t) -> float:
    return 0.5 * np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1).sum()


def place_on(turned, a):
    """A circle of radius 1: flat about the origin to be pushed, upright about (3, 0, 0) to be turned."""
    return (3 + math.cos(a), 0.0, math.sin(a)) if turned else (math.cos(a), math.sin(a), 0.0)


def profile(g, kind, turned) -> int:
    at, axis = ((3, 0, 0), (0, -1, 0)) if turned else ((0, 0, 0), (0, 0, 1))
    a, b = START, START + QUARTER
    if kind == "bspline":  # the same quarter as a rational curve, over knots that are far from 0 and 1
        c, r, mid = (3.0 if turned else 0.0), math.sqrt(2), (a + b) / 2
        x, y = r * math.cos(mid), r * math.sin(mid)
        ctrl = [place_on(turned, a), (c + x, 0.0, y) if turned else (x, y, 0.0), place_on(turned, b)]
        body = struct.pack("<3i", 2, 0, 0) + points(ctrl) + struct.pack("<i2d2i", 2, 30.0, 70.0, 3, 3)
        return g.add(BSPLINE_CURVE, body + struct.pack("<i3d", 1, 1.0, 1 / r, 1.0))
    circle = g.add(CIRCLE, struct.pack("<id", g.placement3(at, axis), 1.0))
    return circle if kind == "circle" else arc(g, circle, a, b)


def outline(turned, backwards, n=12):
    along = [START + QUARTER * i / n for i in range(n + 1)]
    if not turned:
        low = [place_on(False, a) for a in along]
        pts = low + [(x, y, 2.0) for x, y, _ in reversed(low)]
    else:

        def turn(a, u):
            x, _, z = place_on(True, a)
            return (x * math.cos(u), x * math.sin(u), z)

        turns = [QUARTER * i / n for i in range(n + 1)]
        pts = [turn(a, 0) for a in along] + [turn(along[-1], u) for u in turns[1:]]
        pts += [turn(a, QUARTER) for a in reversed(along[:-1])] + [turn(along[0], u) for u in reversed(turns[1:-1])]
        pts.reverse()
    # A profile that runs backwards turns the surface's normal round, and the outline goes round it the other way.
    return pts[::-1] if backwards else pts


def outward(turned, p):
    """The normals of the exact surface, away from the middle of the circle."""
    middle = np.zeros_like(p)
    if turned:
        middle[:, :2] = 3 * p[:, :2] / np.linalg.norm(p[:, :2], axis=1)[:, None]
    else:
        middle[:, 2] = p[:, 2]
    return p - middle


@pytest.mark.parametrize("pipeline", ["libtess2", "cdt"])
@pytest.mark.parametrize("turned", [False, True], ids=["pushed", "turned"])
@pytest.mark.parametrize("backwards", [False, True], ids=["forwards", "backwards"])
@pytest.mark.parametrize("kind", ["circle", "arc", "bspline"])
def test_a_curve_in_a_chain_is_the_curve(kind, backwards, turned, pipeline):
    g = Ngeom()
    blob = swept_face(g, chain(g, (profile(g, kind, turned), int(not backwards))), turned, outline(turned, backwards))
    p, n, t = mesh(blob, pipeline)
    exact = QUARTER * (3 * QUARTER + math.sin(START + QUARTER) - math.sin(START)) if turned else 2.0 * QUARTER
    assert area(p, t) == pytest.approx(exact, rel=0.01)

    border = np.array(outline(turned, backwards))
    assert np.allclose(p.min(axis=0), border.min(axis=0), atol=0.01)
    assert np.allclose(p.max(axis=0), border.max(axis=0), atol=0.01)

    # The surface's normal is the profile's direction times the way it is pushed, or turned. By area, as the normals
    # of the thinnest triangles say little.
    corners = p[t]
    across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    weight = np.linalg.norm(across, axis=1)
    out = outward(turned, corners.mean(axis=1)) * (-1 if backwards else 1)
    out /= np.linalg.norm(out, axis=1)[:, None]
    assert np.einsum("ij,ij->", across, out) / weight.sum() > 0.995
    assert np.einsum("ij,ij->i", n[t].mean(axis=1), out) @ weight / weight.sum() > 0.97


@pytest.mark.parametrize("pipeline", ["libtess2", "cdt"])
def test_curves_of_several_kinds_in_a_chain(pipeline):
    """A line, a quarter circle that runs backwards and a polyline: each in its place, pushed by 2."""
    g = Ngeom()
    circle = g.add(CIRCLE, struct.pack("<id", g.placement3((2, 1, 0)), 1.0))
    line = g.add(10, struct.pack("<6d", 0, 0, 0, 2, 0, 0))  # from its point, over its direction
    bend = arc(g, circle, -QUARTER, 0)
    rest = polyline(g, [(3, 4, 0), (3, 2, 0), (3, 1, 0)])
    low = [(0, 0, 0), (2, 0, 0)]
    low += [(2 + math.cos(a), 1 + math.sin(a), 0) for a in (QUARTER * (i / 8 - 1) for i in range(1, 9))] + [(3, 4, 0)]
    blob = swept_face(g, chain(g, (line, 1), (bend, 1), (rest, 0)), False, low + [(x, y, 2) for x, y, _ in low[::-1]])
    p, _, t = mesh(blob, pipeline)
    assert area(p, t) == pytest.approx(2 * (2 + QUARTER + 3), rel=0.01)
    assert np.allclose([p.min(axis=0), p.max(axis=0)], [(0, 0, 0), (3, 4, 2)], atol=1e-5)


@pytest.mark.parametrize("pipeline", ["libtess2", "cdt"])
def test_a_long_chain_keeps_to_its_folds(pipeline):
    """200 half circles, up and down in turn: a search that starts from a few places lands on other ones."""
    g, curves, low, steps = Ngeom(), [], [], 12
    for i in range(200):
        circle = g.add(CIRCLE, struct.pack("<id", g.placement3((2 * i + 1, 0, 0)), 1.0))
        up = i % 2 == 0
        curves.append((arc(g, circle, 0 if up else math.pi, math.pi if up else 2 * math.pi), int(not up)))
        for j in range(0 if i == 0 else 1, steps + 1):
            a = math.pi * (1 - j / steps if up else 1 + j / steps)
            low.append((2 * i + 1 + math.cos(a), math.sin(a), 0.0))
    blob = swept_face(g, chain(g, *curves), False, low + [(x, y, 2.0) for x, y, _ in low[::-1]])
    p, _, t = mesh(blob, pipeline, deflection=0.01)
    assert 200 * 2 * steps * 2 * math.sin(math.pi / steps / 2) * 0.999 < area(p, t) < 200 * 2 * math.pi * 1.001


@pytest.mark.parametrize("off", [1.0, 0.5], ids=["all", "half"])
def test_an_outline_off_a_long_chain_ends_soon(off):
    """No point beside the surface has a place on it, and each may not cost a look at the whole chain.

    That takes a minute or more for 6,000 curves, where it should be well below a second.
    """
    g, n = Ngeom(), 6000
    low = [(float(i), 0.5 * (i % 2), 0.0) for i in range(n + 1)]
    curve = chain(g, *[(polyline(g, low[i : i + 2]), 1) for i in range(n)])
    border = low + [(x, y, 2.0) for x, y, _ in low[::-1]]
    first = int(len(border) * (1 - off))
    border = border[:first] + [(x, y + 7, z) for x, y, z in border[first:]]
    blob = swept_face(g, curve, False, border)
    start = time.perf_counter()
    m = cad.tessellate_stream(blob, deflection=0.01, angular_deg=10.0)
    assert time.perf_counter() - start < 15
    assert len(m.indices) == 0


# --- coordinates too large to compute with ------------------------------------------------------------

# From about 1.3e154 on a square is infinite, and already the sum of two a little below.
BAD = {"nan": math.nan, "inf": math.inf, "1e154": 1e154, "1e155": 1e155, "1e200": 1e200, "1e300": 1e300}

RUN = """
import sys
import adacpp.cad as cad
for name in sys.argv[2:]:
    blob = open(name, "rb").read()
    try:
        m = cad.tessellate_stream(blob)
        d = cad.stream_ngeom_to_glb([("part", blob)], sys.argv[1], num_threads=1)
        print("MESH", len(m.indices) // 3, d["triangles"], d["faces_total"], d["faces_dropped"], flush=True)
    except RuntimeError as e:
        print("REFUSED", e, flush=True)
"""


def sound(turned):
    """A profile with a kink, the outline of a face on its surface, and the face's area.

    It is pushed by 2, or turned by a quarter about the line it stands beside.
    """
    if not turned:
        along = [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 2.0, 0.0)]
        return along, along + [(x, y, 2.0) for x, y, _ in reversed(along)], 2 * (1 + math.sqrt(2))
    along = [(2.0, 0.0, 0.0), (2.5, 0.0, 1.0), (2.5, 0.0, 2.0)]

    def turn(p, u):
        return (p[0] * math.cos(u), p[0] * math.sin(u), p[2])

    turns = [QUARTER * i / 12 for i in range(13)]
    border = [turn(along[0], u) for u in turns] + [turn(along[1], QUARTER)]
    border += [turn(along[2], u) for u in reversed(turns)] + [along[1]]
    return along, border, QUARTER * sum((a[0] + b[0]) / 2 * math.dist(a, b) for a, b in pairwise(along))


def damaged(kind, turned, where="nothing", bad=0.0) -> bytes:
    g = Ngeom()
    along, border, _ = sound(turned)
    direction, depth = [0.0, 0.0, 1.0], 2.0
    if where == "profile":
        along[1] = (bad, *along[1][1:])
    elif where == "outline":
        border[3] = (border[3][0], bad, border[3][2])
    elif where == "direction":
        direction[0] = bad
    elif where == "depth":
        depth = bad
    curve = polyline(g, along)
    if kind == "chain":
        curve = chain(g, (curve, 1))
    return swept_face(g, curve, turned, border, direction, depth)


def run(tmp_path, *blobs) -> list[str]:
    """What becomes of the buffers in a process of their own: a line each."""
    names = []
    for i, blob in enumerate(blobs):
        names.append(str(tmp_path / f"{i}.ngeom"))
        (tmp_path / f"{i}.ngeom").write_bytes(blob)
    r = subprocess.run(
        [sys.executable, "-c", RUN, str(tmp_path / "out.glb"), *names],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
    )
    assert r.returncode == 0, f"ended with {r.returncode}: {r.stderr[-500:]}"
    return r.stdout.splitlines()


@pytest.mark.parametrize("pipeline", ["libtess2", "cdt"])
@pytest.mark.parametrize("turned", [False, True], ids=["pushed", "turned"])
@pytest.mark.parametrize("kind", ["polyline", "chain"])
def test_the_face_without_damage_is_sound(kind, turned, pipeline):
    p, _, t = mesh(damaged(kind, turned), pipeline)
    _, border, exact = sound(turned)
    assert area(p, t) == pytest.approx(exact, rel=0.01)
    assert np.allclose([p.min(axis=0), p.max(axis=0)], [np.min(border, axis=0), np.max(border, axis=0)], atol=0.01)


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("turned", [False, True], ids=["pushed", "turned"])
@pytest.mark.parametrize("kind", ["polyline", "chain"])
def test_a_profile_too_large_is_counted_as_not_meshed(kind, turned, bad, tmp_path):
    """The squares of such a point overflow, and the search for a place on the profile comes to NaN."""
    (line,) = run(tmp_path, damaged(kind, turned, "profile", BAD[bad]))
    assert line == "MESH 0 0 1 1" or (line.startswith("REFUSED") and bad in ("nan", "inf"))


@pytest.mark.parametrize("where", ["outline", "direction", "depth"])
@pytest.mark.parametrize("turned", [False, True], ids=["pushed", "turned"])
@pytest.mark.parametrize("kind", ["polyline", "chain"])
def test_other_numbers_too_large_end_in_a_mesh_or_a_reason(kind, turned, where, tmp_path):
    """What is left of such a face isn't told here, only that it is counted when nothing is."""
    lines = run(tmp_path, *(damaged(kind, turned, where, bad) for bad in BAD.values()))
    assert len(lines) == len(BAD)
    for bad, line in zip(BAD, lines):
        if line.startswith("REFUSED"):
            assert bad in ("nan", "inf"), (bad, line)
        else:
            _, triangles, total, dropped = map(int, line.split()[1:])
            assert total == 1 and dropped == (triangles == 0), (bad, line)
