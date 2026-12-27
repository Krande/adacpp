"""Convex-contact clash detection on coal -- the same C++ as the ``adacpp_clash`` wasm module.

:func:`find_convex_contacts` takes one mesh per member (its convex hull is taken here) and reports every
pair that touches or overlaps within ``security_margin``: the nearest point on each, coal's contact
normal (from the first mesh towards the second), the signed penetration depth (coal's sign: negative
is overlap) and the contact-patch area. Compiled once and called from Python and from the browser, so
a worker and a browser report the same contacts.

:func:`candidate_pairs` (the broad phase) and :func:`patch_area` (one patch's area) are exposed for
testing and for callers that measure patches themselves.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ._ada_cpp_ext_impl import clash as _clash

DEFAULT_SECURITY_MARGIN = _clash.DEFAULT_SECURITY_MARGIN
DEFAULT_MIN_CONTACT_AREA = _clash.DEFAULT_MIN_CONTACT_AREA
DEFAULT_LINE_CONTACT_THICKNESS = _clash.DEFAULT_LINE_CONTACT_THICKNESS


def _triples(a, what: str) -> np.ndarray:
    """``a`` as ``(n, 3)``. A flat list of triples and an empty array of any shape are taken as well; rows
    of another width are refused, since reshaping them would mix the coordinates of different points."""
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] == 3:
        return a
    if a.size and (a.shape[-1] != 3 if a.ndim > 1 else a.size % 3):
        raise ValueError(f"{what} must be (n, 3), got shape {a.shape}")
    return a.reshape(-1, 3)


def _points(a, what: str) -> np.ndarray:
    return np.ascontiguousarray(_triples(np.asarray(a, dtype=np.float64), what))


def _indices(a, what: str) -> np.ndarray:
    a = _triples(a, what)
    if a.dtype == np.uint32:
        return np.ascontiguousarray(a)
    with np.errstate(invalid="ignore"):
        out = np.ascontiguousarray(a, dtype=np.uint32)
    if not np.array_equal(out, a):  # the cast wraps and truncates silently
        raise ValueError(f"{what} must be whole numbers from 0 to {2**32 - 1}")
    return out


def find_convex_contacts(
    vertices: Sequence[np.ndarray],
    triangles: Sequence[np.ndarray] | None = None,
    security_margin: float = DEFAULT_SECURITY_MARGIN,
    min_contact_area: float = DEFAULT_MIN_CONTACT_AREA,
    line_contact_thickness: float = DEFAULT_LINE_CONTACT_THICKNESS,
    hull: bool = True,
) -> dict:
    """Every touching / overlapping pair among the meshes ``(vertices[k], triangles[k])``.

    ``vertices[k]`` is ``(n, 3)``; an empty mesh is allowed and touches nothing. With ``hull`` (the
    default) each mesh's convex hull is taken from its vertices and ``triangles`` may be omitted.
    Without it the meshes must be convex hulls already and ``triangles[k]`` ``(m, 3)`` indexes them.

    Returns a dict of columns, one row per contact, in ``(i, j)`` order: ``pairs`` ``(k, 2)`` int64 with
    ``i < j``, ``near1`` / ``near2`` / ``normal`` ``(k, 3)``, ``penetration_depth`` ``(k,)`` and
    ``contact_area`` ``(k,)``; ``patches`` -- per contact, a list of coal's contact-patch polygons, each
    ``{"normal": (3,), "points1": (m, 3) on mesh i, "points2": (m, 3) on mesh j}``; plus ``failures`` --
    ``(i, j, reason)`` for pairs coal could not evaluate
    -- ``candidate_pairs``, ``below_min_area`` and ``degenerate``, the meshes with no solid hull.

    A negative ``security_margin`` keeps only pairs that overlap by at least that much. Raises ``ValueError``
    naming the mesh for vertices that are not ``(n, 3)`` or not finite and, without ``hull``, for triangles
    that are missing or index past the vertices; also for an option that is not finite, and for a negative
    ``min_contact_area`` or ``line_contact_thickness``.
    """
    if triangles is None:
        if not hull:
            raise ValueError("find_convex_contacts: triangles are required when hull=False")
        triangles = [()] * len(vertices)
    if len(vertices) != len(triangles):
        raise ValueError("find_convex_contacts: one triangle array per vertex array")
    vs = [_points(v, f"mesh {k}: vertices") for k, v in enumerate(vertices)]
    if hull:  # the triangles are not read, whatever they hold
        ts = [np.empty((0, 3), dtype=np.uint32)] * len(vs)
    else:
        ts = [_indices(t, f"mesh {k}: triangles") for k, t in enumerate(triangles)]
    return _clash.find_convex_contacts(
        vs, ts, float(security_margin), float(min_contact_area), float(line_contact_thickness), bool(hull)
    )


def find_glb_contacts(
    glb,
    security_margin: float = DEFAULT_SECURITY_MARGIN,
    min_contact_area: float = DEFAULT_MIN_CONTACT_AREA,
    line_contact_thickness: float = DEFAULT_LINE_CONTACT_THICKNESS,
    up_axis: str = "z",
) -> dict:
    """The same check on the members of a viewer GLB -- ``glb`` is the GLB's bytes or a path to it.

    Each element of the GLB's ``id_hierarchy`` / ``draw_ranges`` tables is one member (keyed by its
    element id; names may repeat), hulled from the vertices its triangles use. The result is
    :func:`find_convex_contacts`'s plus ``members``: ``[(element id, name)]``, which the contact
    indices refer to. Coordinates are the Z-up model frame; ``up_axis`` is the GLB's own ("z" for
    adapy's GLBs, "y" for a glTF-convention mesh delivery). The browser runs the same C++ on the same
    bytes through the ``adacpp_clash`` wasm module (``findGlbContacts``).
    """
    if not isinstance(glb, (bytes, bytearray, memoryview)):
        glb = str(glb)
    elif not isinstance(glb, bytes):
        glb = bytes(glb)
    return _clash.find_glb_contacts(
        glb, float(security_margin), float(min_contact_area), float(line_contact_thickness), str(up_axis)
    )


def glb_members(glb, up_axis: str = "z") -> list[tuple[str, str, np.ndarray]]:
    """The members of a viewer GLB as ``[(element id, name, vertices (n, 3))]`` in the Z-up model
    frame -- exactly what :func:`find_glb_contacts` measures."""
    if not isinstance(glb, (bytes, bytearray, memoryview)):
        glb = str(glb)
    elif not isinstance(glb, bytes):
        glb = bytes(glb)
    return [tuple(m) for m in _clash.glb_members(glb, str(up_axis))]


def convex_hull(points) -> tuple[np.ndarray, np.ndarray]:
    """The convex hull of ``points`` ``(n, 3)``: ``(vertices (m, 3), triangles (t, 3) uint32)``,
    outward-wound. Both are empty when the points span no volume."""
    return _clash.convex_hull(_points(points, "points"))


def candidate_pairs(lo: np.ndarray, hi: np.ndarray, security_margin: float) -> list[tuple[int, int]]:
    """Index pairs ``(i, j)``, ``i < j``, sorted, whose boxes come within ``security_margin`` on every axis."""
    return [tuple(p) for p in _clash.candidate_pairs(_points(lo, "lo"), _points(hi, "hi"), float(security_margin))]


def patch_area(points, normal, line_contact_thickness: float = DEFAULT_LINE_CONTACT_THICKNESS) -> float:
    """The area of one contact patch: ``points`` ``(n, 3)`` in the plane with ``normal``."""
    pts = _points(points, "points")
    n = [float(x) for x in np.asarray(normal, dtype=np.float64).reshape(3)]
    return _clash.patch_area(pts, n, float(line_contact_thickness))


__all__ = [
    "DEFAULT_LINE_CONTACT_THICKNESS",
    "DEFAULT_MIN_CONTACT_AREA",
    "DEFAULT_SECURITY_MARGIN",
    "candidate_pairs",
    "convex_hull",
    "find_convex_contacts",
    "find_glb_contacts",
    "glb_members",
    "patch_area",
]
