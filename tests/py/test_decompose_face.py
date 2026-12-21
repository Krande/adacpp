"""decompose_face: any face as plain data an exporter can write as B-rep topology.

A plane face and a B-spline face are each split by one straight curve with
imprint_advanced_faces; the sub-faces decompose into the right surface type,
edge count and curve types, and every 3D curve and pcurve, evaluated here from
the returned numbers alone, lands on the edge's own end points at the reported
parameters. Evaluating from the data (not through the kernel) is the point:
it is what a writer that never sees the OCC shape will do.
"""

import math

import pytest

cad = pytest.importorskip("adacpp.cad")

TOL = 1e-7


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _dist(a, b):
    return math.sqrt(sum(d * d for d in _sub(a, b)))


def _find_span(knots_flat, degree, t):
    n = len(knots_flat) - degree - 1
    if t >= knots_flat[n]:
        return n - 1
    lo = degree
    for i in range(degree, n):
        if knots_flat[i] <= t < knots_flat[i + 1]:
            lo = i
    return lo


def _de_boor(poles, weights, knots, mults, degree, t):
    """Point on a (rational) B-spline, any dimension; non-periodic data only."""
    flat = [k for k, m in zip(knots, mults) for _ in range(m)]
    w = weights or [1.0] * len(poles)
    dim = len(poles[0])
    hom = [[p[c] * wi for c in range(dim)] + [wi] for p, wi in zip(poles, w)]
    k = _find_span(flat, degree, t)
    d = [list(hom[j + k - degree]) for j in range(degree + 1)]
    for r in range(1, degree + 1):
        for j in range(degree, r - 1, -1):
            i = j + k - degree
            den = flat[i + degree - r + 1] - flat[i]
            a = 0.0 if den == 0 else (t - flat[i]) / den
            d[j] = [(1 - a) * d[j - 1][c] + a * d[j][c] for c in range(dim + 1)]
    return [d[degree][c] / d[degree][dim] for c in range(dim)]


def _eval_curve(c, t):
    if c.type == "line":
        return [c.location[i] + t * c.direction[i] for i in range(3)]
    if c.type in ("circle", "ellipse"):
        a = c.radius if c.type == "circle" else c.major_radius
        b = c.radius if c.type == "circle" else c.minor_radius
        return [
            c.location[i] + a * math.cos(t) * c.x_direction[i] + b * math.sin(t) * c.y_direction[i] for i in range(3)
        ]
    assert c.type == "bspline" and not c.periodic
    return _de_boor(c.poles, c.weights, c.knots, c.multiplicities, c.degree, t)


def _eval_surface(s, u, v):
    if s.type == "plane":
        return [s.location[i] + u * s.x_direction[i] + v * s.y_direction[i] for i in range(3)]
    if s.type == "cylinder":
        return [
            s.location[i] + s.radius * (math.cos(u) * s.x_direction[i] + math.sin(u) * s.y_direction[i]) + v * s.axis[i]
            for i in range(3)
        ]
    assert s.type == "bspline"
    # Tensor product: evaluate each u-row of poles along v, then the results along u.
    weights = s.weights
    rows = []
    row_w = []
    for iu, row in enumerate(s.poles):
        wr = weights[iu] if weights else None
        hom = [
            [p[0] * (wr[j] if wr else 1), p[1] * (wr[j] if wr else 1), p[2] * (wr[j] if wr else 1)]
            for j, p in enumerate(row)
        ]
        w_sum = _de_boor([[x] for x in wr], None, s.v_knots, s.v_multiplicities, s.v_degree, v)[0] if wr else 1.0
        pt = _de_boor(hom, None, s.v_knots, s.v_multiplicities, s.v_degree, v)
        rows.append(pt)
        row_w.append(w_sum)
    pt = _de_boor(rows, None, s.u_knots, s.u_multiplicities, s.u_degree, u)
    w = _de_boor([[x] for x in row_w], None, s.u_knots, s.u_multiplicities, s.u_degree, u)[0]
    return [x / w for x in pt]


def _eval_pcurve(p, t):
    return _de_boor(p.poles, p.weights, p.knots, p.multiplicities, p.degree, t)


def _assert_round_trip(df):
    assert df.wires
    for wire in df.wires:
        for k, e in enumerate(wire):
            nxt = wire[(k + 1) % len(wire)]
            assert _dist(e.end, nxt.start) < TOL, "wire edges must run end to start, in traversal order"
            if e.degenerated:
                continue
            assert _dist(_eval_curve(e.curve, e.t_start), e.start) < TOL
            assert _dist(_eval_curve(e.curve, e.t_end), e.end) < TOL
            assert e.same_sense == (e.t_start < e.t_end)
            assert e.has_pcurve
            a = _eval_pcurve(e.pcurve, e.pcurve_t_start)
            b = _eval_pcurve(e.pcurve, e.pcurve_t_end)
            assert _dist(_eval_surface(df.surface, *a), e.start) < TOL
            assert _dist(_eval_surface(df.surface, *b), e.end) < TOL
            assert e.pcurve_same_sense == (e.same_sense == (e.pcurve_t_start < e.pcurve_t_end))


def _bottom_face(box):
    zmin = cad.bbox(box)[2]
    for f in cad.faces(box):
        b = cad.bbox(f)
        if abs(b[2] - zmin) < 1e-9 and abs(b[5] - zmin) < 1e-9:
            return f
    raise AssertionError("no z-min face on the box")


def _curve_types(df):
    out = {}
    for w in df.wires:
        for e in w:
            out[e.curve.type] = out.get(e.curve.type, 0) + 1
    return out


def test_plane_face_split_by_a_line():
    face = _bottom_face(cad.make_box(2.0, 2.0, 2.0))
    z = cad.bbox(face)[2]
    res = cad.imprint_advanced_faces([face], [[(0.0, -1.5, z), (0.0, 1.5, z)]], 1e-6)
    subs = res.sub_faces[0]
    assert len(subs) == 2

    for sf in subs:
        df = cad.decompose_face(sf)
        assert df.surface.type == "plane"
        assert abs(abs(df.surface.axis[2]) - 1.0) < 1e-12
        assert len(df.wires) == 1 and len(df.wires[0]) == 4
        assert _curve_types(df) == {"line": 4}
        for e in df.wires[0]:
            # Each piece is 1 x 2: the edges along x span 1, those along y span 2.
            span = abs(e.t_end - e.t_start)
            along_y = abs(e.curve.direction[1]) > 1 - 1e-12
            assert math.isclose(span, 2.0 if along_y else 1.0, abs_tol=1e-9)
        _assert_round_trip(df)


def _bspline_face():
    """Degree 2 along x (a bump in z), degree 1 along y: the line x=0.5, z=0.2 lies on it."""
    xs, zs = (0.0, 0.5, 1.0), (0.0, 0.4, 0.0)
    cps = [[[x, 0.0, z], [x, 1.0, z]] for x, z in zip(xs, zs)]

    def pcurve_line(u0, v0, u1, v1):
        return [6, 1, 0, 0, 2, u0, v0, u1, v1, 2, 0.0, 1.0, 2, 2]

    loop = [pcurve_line(0, 0, 1, 0), pcurve_line(1, 0, 1, 1), pcurve_line(1, 1, 0, 1), pcurve_line(0, 1, 0, 0)]
    return cad.build_advanced_face_bspline(2, 1, cps, [0.0, 1.0], [0.0, 1.0], [3, 3], [2, 2], [], [loop])


def test_bspline_face_split_by_a_line():
    face = _bspline_face()
    whole = cad.decompose_face(face)
    assert whole.surface.type == "bspline"
    assert (whole.surface.u_degree, whole.surface.v_degree) == (2, 1)
    _assert_round_trip(whole)

    res = cad.imprint_advanced_faces([face], [[(0.5, -0.5, 0.2), (0.5, 1.5, 0.2)]], 1e-6)
    subs = res.sub_faces[0]
    assert len(subs) == 2

    for sf in subs:
        df = cad.decompose_face(sf)
        assert df.surface.type == "bspline"
        assert len(df.wires) == 1 and len(df.wires[0]) == 4
        types = _curve_types(df)
        assert set(types) <= {"line", "bspline"} and sum(types.values()) == 4
        assert types.get("bspline", 0) >= 2, "the two curved sides along x are B-splines"
        cuts = [e for e in df.wires[0] if abs(e.start[0] - 0.5) < 1e-7 and abs(e.end[0] - 0.5) < 1e-7]
        assert len(cuts) == 1
        cut = cuts[0]
        assert cut.curve.type == "line"
        # It spans the surface's full width, y in [0, 1], whichever way the wire runs it.
        assert math.isclose(abs(cut.t_end - cut.t_start), 1.0, abs_tol=1e-7)
        assert sorted((cut.start[1], cut.end[1])) == pytest.approx([0.0, 1.0], abs=1e-7)
        _assert_round_trip(df)

    # The two pieces walk the shared cut in opposite directions.
    cut_dirs = []
    for sf in subs:
        df = cad.decompose_face(sf)
        cut = next(e for e in df.wires[0] if abs(e.start[0] - 0.5) < 1e-7 and abs(e.end[0] - 0.5) < 1e-7)
        cut_dirs.append(cut.end[1] - cut.start[1])
    assert cut_dirs[0] * cut_dirs[1] < 0


def test_cylinder_face_reports_circles_and_a_seam():
    cyl = cad.make_cylinder(1.0, 2.0)
    lateral = [f for f in cad.faces(cyl) if cad.decompose_face(f).surface.type == "cylinder"]
    assert len(lateral) == 1
    df = cad.decompose_face(lateral[0])
    assert df.surface.radius == pytest.approx(1.0)
    edges = df.wires[0]
    assert sum(e.curve.type == "circle" for e in edges) == 2
    assert sum(e.seam for e in edges) == 2, "a seam is walked twice, once per pcurve"
    _assert_round_trip(df)


def test_shape_without_a_face_raises():
    edge = cad.edges(cad.make_box(1.0, 1.0, 1.0))[0]
    with pytest.raises(ValueError, match="no face"):
        cad.decompose_face(edge)
