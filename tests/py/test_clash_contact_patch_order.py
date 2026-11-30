"""adacpp.clash: a contact patch must not depend on the order of a mesh's vertices.

Two convex meshes resting face to face: a 0.15 x 0.20 x 0.15 box whose top face carries extra vertices along its
straight edges (collinear points -- valid convex input, and what a CAD tessellation of a flat face often gives),
and a 0.20 x 0.15 x 0.01 plate lying on it, overlapping the box's top by 0.10 x 0.15. The contact patch is that
overlap: 15 000 mm2, whatever order the box's vertices come in.

Up to 0.50.0 (coal v3.0.4 compiled in, unpatched) it was not. Renumbering the box's vertices -- same points, same
triangles, nothing geometric changed -- gave a different contact area in a fraction of the orderings, on every
build (MSVC, GCC, clang/wasm) and with ``hull`` True or False: 52 mm2 to 14 000 mm2, and in some orderings no
contact at all. The contact normal (0, 0, 1) and distance 0 were right in every wrong case; the patch polygon was
what went wrong. Which build failed which ordering differed, which is why the same input could measure differently
on two platforms. The cause was coal's support-set hull; src/clash/coal_support_set_hull.cpp replaces it.
"""

import numpy as np
import pytest

clash = pytest.importorskip("adacpp.clash")

#: The overlap of the plate with the box's top face [m2].
OVERLAP = 0.10 * 0.15
ORDERINGS = 200


def _box_with_edge_points():
    """The box: 4 points along each top edge (corners included), a top centre point, 4 bottom corners. Fanned top,
    two-triangle bottom, each side a strip from the top edge points to the bottom corners under it."""
    x0, x1, y0, y1, z1 = 0.0, 0.15, 0.0, 0.20, 0.15
    top = []
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        for s in np.linspace(0.0, 1.0, 5)[:-1]:
            top.append((a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), z1))
    top = np.array(top)
    bottom = np.array([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)])
    v = np.vstack([top, bottom, [((x0 + x1) / 2, (y0 + y1) / 2, z1)]])
    nt, b, ctr = len(top), len(top), len(v) - 1
    tris = [(ctr, k, (k + 1) % nt) for k in range(nt)] + [(b, b + 2, b + 1), (b, b + 3, b + 2)]
    for k in range(nt):
        side = k // 4  # 4 top points per side, in order
        tris += [(k, b + side, (k + 1) % nt), ((k + 1) % nt, b + side, b + (side + 1) % 4)]
    return v, np.array(tris, dtype=np.uint32)


def _plate():
    z = 0.15
    v = np.array(
        [
            (0.05, 0.05, z),
            (0.25, 0.05, z),
            (0.25, 0.20, z),
            (0.05, 0.20, z),
            (0.05, 0.05, z + 0.01),
            (0.25, 0.05, z + 0.01),
            (0.25, 0.20, z + 0.01),
            (0.05, 0.20, z + 0.01),
        ]
    )
    t = np.array(
        [
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (1, 2, 6),
            (1, 6, 5),
            (2, 3, 7),
            (2, 7, 6),
            (3, 0, 4),
            (3, 4, 7),
        ],
        dtype=np.uint32,
    )
    return v, t


def _areas(hull: bool) -> list:
    """The contact area for the box's vertices in ORDERINGS orders (the first as built); None for no contact."""
    box_v, box_t = _box_with_edge_points()
    plate_v, plate_t = _plate()
    rng = np.random.default_rng(1)
    out = []
    for k in range(ORDERINGS):
        perm = np.arange(len(box_v)) if k == 0 else rng.permutation(len(box_v))
        inv = np.empty_like(perm)
        inv[perm] = np.arange(len(perm))
        found = clash.find_convex_contacts(
            [np.ascontiguousarray(box_v[perm]), plate_v],
            None if hull else [inv[box_t].astype(np.uint32), plate_t],
            security_margin=0.01,
            min_contact_area=1e-6,
            line_contact_thickness=0.001,
            hull=hull,
        )
        out.append(float(found["contact_area"][0]) if len(found["contact_area"]) else None)
    return out


@pytest.mark.parametrize("hull", [False, True], ids=["convex-as-given", "hulled"])
def test_the_patch_does_not_depend_on_the_vertex_order(hull):
    areas = _areas(hull)
    wrong = [(k, a) for k, a in enumerate(areas) if a is None or abs(a - OVERLAP) > 1e-9]
    assert not wrong, (
        f"{len(wrong)} of {ORDERINGS} orderings of the same box give another contact area "
        f"(ordering, m2; None = no contact): {wrong[:10]}"
    )
