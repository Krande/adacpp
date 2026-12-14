"""edge_samples / edge_values / edge_parameter_range: exact curve evaluation on every edge type.

Each edge is built from an edge record (``build_wire``) whose curve has a closed-form
parameterisation, so the sampled points are checked against it directly.
"""

import math

import numpy as np
import pytest

from adacpp import cad


def _one_edge(record):
    edges = cad.edges(cad.build_wire([record]))
    assert len(edges) == 1
    return edges[0]


def _check_samples(edge, n, expected_at):
    u0, u1 = cad.edge_parameter_range(edge)
    us = [u0 + (u1 - u0) * k / (n - 1) for k in range(n)]
    got = np.asarray(cad.edge_samples(edge, n)[0], float)
    want = np.asarray([expected_at(u) for u in us], float)
    assert got.shape == (n, 3)
    np.testing.assert_allclose(got, want, atol=1e-9)
    np.testing.assert_allclose(np.asarray(cad.edge_values(edge, us), float), want, atol=1e-9)
    return u0, u1


def test_line():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([4.0, 6.0, 3.0])
    d = (b - a) / np.linalg.norm(b - a)
    edge = _one_edge([0, *a, *b])
    u0, u1 = _check_samples(edge, 6, lambda u: a + u * d)
    assert u1 - u0 == pytest.approx(5.0)


def test_circle_arc():
    c, r = np.array([0.5, -1.0, 2.0]), 2.0
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    edge = _one_edge([5, *c, 0, 0, 1, *x, r, 0.25, 2.0])
    u0, u1 = _check_samples(edge, 7, lambda u: c + r * math.cos(u) * x + r * math.sin(u) * y)
    assert (u0, u1) == pytest.approx((0.25, 2.0))


def test_full_ellipse():
    c, a, b = np.array([1.0, 2.0, 3.0]), 3.0, 1.0
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    edge = _one_edge([4, *c, 0, 0, 1, *x, a, b, 0, 0, 0, 0, 0, 0, 0])
    u0, u1 = _check_samples(edge, 9, lambda u: c + a * math.cos(u) * x + b * math.sin(u) * y)
    assert (u0, u1) == pytest.approx((0.0, 2 * math.pi))
    # Not a circle: the quarter point sits on the minor axis.
    q = cad.edge_values(edge, [math.pi / 2])[0]
    assert q == pytest.approx((1.0, 3.0, 3.0))


def test_bspline():
    # Degree-2 clamped B-spline over poles (0,0,0), (1,1,0), (2,0,0) on [0, 1]:
    # C(t) = (2t, 2t(1 - t), 0).
    rec = [3, 2, 0, 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 1, 1, 0, 2, 0, 0, 2, 0.0, 1.0, 3, 3]
    edge = _one_edge(rec)
    u0, u1 = _check_samples(edge, 5, lambda t: (2 * t, 2 * t * (1 - t), 0.0))
    assert (u0, u1) == pytest.approx((0.0, 1.0))


def test_shape_edges_order_and_ends():
    box = cad.make_box(1, 2, 3)
    edges = cad.edges(box)
    samples = cad.edge_samples(box, 3)
    assert len(samples) == len(edges) == 12
    for e, s in zip(edges, samples):
        u0, u1 = cad.edge_parameter_range(e)
        np.testing.assert_allclose(s, cad.edge_values(e, [u0, 0.5 * (u0 + u1), u1]), atol=1e-12)
        ends = {tuple(np.round(p, 9)) for p in cad.vertex_points(e)}
        assert {tuple(np.round(s[0], 9)), tuple(np.round(s[-1], 9))} == ends


def test_n_one_and_errors():
    edge = _one_edge([0, 0, 0, 0, 1, 0, 0])
    assert cad.edge_samples(edge, 1)[0] == [pytest.approx((0.0, 0.0, 0.0))]
    with pytest.raises(ValueError):
        cad.edge_samples(edge, 0)
    with pytest.raises(ValueError):
        cad.edge_values(cad.make_box(1, 1, 1), [0.0])
