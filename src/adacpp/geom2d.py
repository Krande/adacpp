"""2D polygons with holes: booleans, offsetting and queries, on Clipper2.

The same C++ (``src/geom2d``) runs here and in the browser (the ``adacpp_geom2d`` wasm module).

Data model
----------
A *ring* is an ``(n, 2)`` array of vertices, implicitly closed (a repeated first vertex at the end is
ignored). A *polygon* is a list of rings: ring 0 is the outer boundary, the rest are holes. Input rings
may have any winding: a ring's role comes from its position. Anything ``numpy.asarray`` turns into
an ``(n, 2)`` float array will do as a ring (a list of ``(x, y)`` tuples, say).

Wherever an operand is taken, it may be one polygon, a list of polygons, or a bare ring (a polygon
without holes). An operand that is a list of polygons stands for their union, overlaps included.

Results
-------
:func:`union`, :func:`union_all`, :func:`difference`, :func:`intersection`, :func:`xor`,
:func:`offset` and :func:`simplify` return a list of polygons, each a list of C-contiguous
``(n, 2)`` float64 arrays, in a canonical form, so results can be pinned in tests:

- outer rings counter-clockwise, holes clockwise;
- each ring starts at its lowest-x vertex (lowest y among ties), with no repeated closing vertex;
- no repeated or collinear vertices;
- holes within a polygon, and the polygons, sorted by that start vertex (x, then y, then the rest);
- an island inside a hole is a polygon of its own; zero-area pieces are dropped, so an empty result
  is ``[]``. Pieces touching at a single vertex are separate polygons.

Precision
---------
Those operations run on 64-bit integers: coordinates are multiplied by ``10**precision`` and rounded,
so every input vertex is snapped to a grid of spacing ``10**-precision`` and every output vertex
(intersection points included) lies on that grid. Features thinner than the grid can vanish. This
replaces ``shapely.set_precision(geom, 10**-precision)`` applied to the result. The default is
:data:`DEFAULT_PRECISION` (8: a 1e-8 grid, coordinates up to about 2e10). ``precision`` may be any
integer from :data:`MIN_PRECISION` to :data:`MAX_PRECISION` (negative means a coarser grid: -2 snaps
to hundreds). A coordinate too large for the grid, or not finite, raises ``ValueError``.

:func:`area`, :func:`orient`, :func:`convex_hull`, :func:`contains_point`, :func:`locate_points`
and :func:`pole_of_inaccessibility` work on the doubles as given, without snapping.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np

from ._ada_cpp_ext_impl import geom2d as _g2

DEFAULT_PRECISION: int = _g2.DEFAULT_PRECISION
MIN_PRECISION: int = _g2.MIN_PRECISION
MAX_PRECISION: int = _g2.MAX_PRECISION
DEFAULT_MAX_CELLS: int = _g2.DEFAULT_MAX_CELLS

Ring = np.ndarray
Polygon = list[np.ndarray]
Join = Literal["round", "miter", "mitre", "square", "bevel"]

__all__ = [
    "DEFAULT_MAX_CELLS",
    "DEFAULT_PRECISION",
    "MAX_PRECISION",
    "MIN_PRECISION",
    "Pole",
    "area",
    "contains_point",
    "convex_hull",
    "difference",
    "intersection",
    "locate_points",
    "offset",
    "orient",
    "pole_of_inaccessibility",
    "simplify",
    "union",
    "union_all",
    "xor",
]


# ---- input normalisation ---------------------------------------------------------------------------


def _ring(r) -> np.ndarray:
    a = np.ascontiguousarray(r, dtype=np.float64)
    if a.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"geom2d: a ring must be an (n, 2) array of coordinates, got shape {a.shape}")
    return a


def _depth(x) -> int:
    """Nesting depth down to a number: 1 for a point, 2 for a ring, 3 for a polygon, 4 for a list of them."""
    d = 0
    while True:
        if isinstance(x, np.ndarray):
            return d + x.ndim
        if isinstance(x, (str, bytes)) or not isinstance(x, Sequence):
            return d
        if len(x) == 0:
            return d + 1
        x = x[0]
        d += 1


def _polygon(p) -> list[np.ndarray]:
    d = _depth(p)
    if d == 2:
        return [_ring(p)]
    if d == 3:
        return [_ring(r) for r in p]
    raise ValueError("geom2d: expected one polygon (a list of (n, 2) rings) or a single ring")


def _polygons(ps) -> list[list[np.ndarray]]:
    """One ring, one polygon or a list of polygons -> a list of polygons."""
    if isinstance(ps, Sequence) and len(ps) == 0:
        return []
    d = _depth(ps)
    if d == 2:
        return [[_ring(ps)]]
    if d == 3:
        return [[_ring(r) for r in ps]]
    if d == 4:
        return [[_ring(r) for r in p] for p in ps]
    raise ValueError("geom2d: expected a ring, a polygon (a list of rings) or a list of polygons")


# ---- booleans and offsetting ----------------------------------------------------------------------


def union(a, b, precision: int = DEFAULT_PRECISION) -> list[Polygon]:
    """The region in ``a`` or ``b``."""
    return _g2.boolean_op("union", _polygons(a), _polygons(b), precision)


def union_all(polys, precision: int = DEFAULT_PRECISION) -> list[Polygon]:
    """The union of every polygon in ``polys``."""
    return _g2.union_all(_polygons(polys), precision)


def difference(a, b, precision: int = DEFAULT_PRECISION) -> list[Polygon]:
    """The region in ``a`` and not in ``b``."""
    return _g2.boolean_op("difference", _polygons(a), _polygons(b), precision)


def intersection(a, b, precision: int = DEFAULT_PRECISION) -> list[Polygon]:
    """The region in both ``a`` and ``b``. Shared edges or vertices alone give ``[]``."""
    return _g2.boolean_op("intersection", _polygons(a), _polygons(b), precision)


def xor(a, b, precision: int = DEFAULT_PRECISION) -> list[Polygon]:
    """The region in exactly one of ``a`` and ``b`` (shapely's ``symmetric_difference``)."""
    return _g2.boolean_op("xor", _polygons(a), _polygons(b), precision)


def offset(
    polys,
    delta: float,
    join: Join = "round",
    miter_limit: float = 2.0,
    arc_tolerance: float | None = None,
    precision: int = DEFAULT_PRECISION,
) -> list[Polygon]:
    """The region of ``polys`` grown by ``delta`` (shrunk when negative): shapely's ``buffer``.

    ``join`` shapes convex corners when growing (concave ones when shrinking): ``"round"`` an arc of
    radius ``|delta|``, ``"miter"`` the sharp corner, ``"square"`` cut square at ``|delta|`` from the
    vertex, ``"bevel"`` cut by the chord between the offset edges. ``miter_limit`` is a multiple of
    ``|delta|``: a mitre that would reach farther is squared off (Clipper2 squares it where shapely
    bevels it). ``arc_tolerance`` is the most a round join's chords may stray from the true arc; the
    default, ``|delta| * (1 - cos(pi / 64))``, gives 64 segments per full circle, as shapely's default
    ``quad_segs=16``. ``delta == 0`` returns the canonical union of ``polys``.

    Shrinking joins the polygons first, so no gap opens along an edge two of them share. A vertex that
    lies on another polygon's slanted edge can round off it and leave a gap thinner than the grid, which
    shrinking opens: give both polygons a vertex there.
    """
    return _g2.offset(_polygons(polys), float(delta), join, float(miter_limit), float(arc_tolerance or 0.0), precision)


def simplify(polys, epsilon: float, precision: int = DEFAULT_PRECISION) -> list[Polygon]:
    """Drop vertices closer than ``epsilon`` to the line through their neighbours, ring by ring, then
    re-union, so the result is valid. Rings that collapse are dropped."""
    return _g2.simplify(_polygons(polys), float(epsilon), precision)


# ---- measures and queries --------------------------------------------------------------------------


def area(poly, signed: bool = False) -> float:
    """Area of one polygon, or the total of a list of polygons.

    Unsigned (the default): ``|outer| - sum(|hole|)`` whatever the windings. ``signed=True``: the sum of
    the shoelace areas of the rings as given (counter-clockwise positive), which equals the unsigned
    area for a polygon oriented as :func:`orient` leaves it, and its negative when fully reversed.
    """
    return float(sum(_g2.area(p, signed) for p in _polygons(poly)))


def orient(poly, ccw: bool = True) -> Polygon:
    """One polygon with the outer ring counter-clockwise and holes clockwise (``ccw=False``: the
    reverse). Rings already right are returned as given; a reversed ring keeps its first vertex.
    Coordinates are not snapped (shapely's ``orient`` with ``sign=1.0`` / ``-1.0``)."""
    return _g2.orient(_polygon(poly), ccw)


def convex_hull(points) -> np.ndarray:
    """Convex hull of an ``(n, 2)`` point array: counter-clockwise from the lowest-x (then lowest-y)
    point, collinear points dropped. Degenerate input gives fewer than 3 rows: the distinct extremes."""
    return _g2.convex_hull(_ring(points))


def locate_points(poly, pts, tol: float = 0.0) -> np.ndarray:
    """Per point, ``int8``: 1 strictly inside the polygon, 0 on its boundary (outer or hole edge,
    exactly or within ``tol``), -1 outside (in a hole counts as outside)."""
    p = np.asarray(pts, dtype=np.float64)
    single = p.ndim == 1
    out = _g2.locate_points(_polygon(poly), _ring(p.reshape(-1, 2)), float(tol))
    return out[0] if single else out


def contains_point(poly, pts, include_boundary: bool = False, tol: float = 0.0) -> np.ndarray | bool:
    """Whether each point lies in the polygon, vectorised over an ``(n, 2)`` array (a single ``(2,)``
    point gives a bool).

    Boundary points (on an outer or hole edge, exactly or within ``tol``) count only with
    ``include_boundary=True``: ``False`` is shapely's ``contains``, ``True`` its ``covers``.
    """
    loc = locate_points(poly, pts, tol)
    res = loc >= 0 if include_boundary else loc > 0
    return bool(res) if np.ndim(res) == 0 else res


class Pole(NamedTuple):
    """Centre and radius of the largest circle inside a polygon."""

    centre: np.ndarray
    radius: float
    converged: bool


def pole_of_inaccessibility(poly, tolerance: float, max_cells: int = DEFAULT_MAX_CELLS) -> Pole:
    """The interior point farthest from the boundary (holes included), and that distance: the centre
    and radius of the largest inscribed circle, as shapely's ``maximum_inscribed_circle``.

    Found by the polylabel grid search to within ``tolerance`` of the optimal radius, evaluating at
    most ``max_cells`` cells. Shapes whose best points form a ridge (a rectangle's midline) need about
    ``ridge_length / tolerance`` cells; when the budget runs out ``converged`` is False and the result
    is the best found so far. A polygon without area gives its first vertex and radius 0.
    A point that is not finite raises ``ValueError``.
    """
    x, y, r, ok = _g2.pole_of_inaccessibility(_polygon(poly), float(tolerance), int(max_cells))
    return Pole(np.array([x, y]), float(r), bool(ok))
