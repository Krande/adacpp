"""Unit tests for Phase 2 CAD and hex-sweep acceleration kernels on ``adacpp.cad``:

- ``extract_cell_topology``
- ``classify_points_batch``
- ``balance_sweep_seeds``
- ``vt_on_segment_batch``
- ``extract_mesh_skin``
- ``solve_laplace``
- ``cap_repair``
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pytest

from adacpp import cad


def _translate(shape, dx: float, dy: float, dz: float, copy: bool = True):
    return cad.transform(shape, [1, 0, 0, dx, 0, 1, 0, dy, 0, 0, 1, dz], copy)


def _reference_on_segment(rep: np.ndarray, s: int, e: int, tol: float) -> list[int]:
    ps, pe = rep[s], rep[e]
    L = float(np.linalg.norm(pe - ps))
    if L <= 0.0:
        return []
    u = (pe - ps) / L
    W = rep - ps
    t = W @ u
    dist = np.linalg.norm(W - t[:, None] * u, axis=1)
    hit = np.nonzero((t > 0) & (t < L) & (dist < tol))[0]
    out = [(float(t[k]), int(k)) for k in hit if k != s and k != e]
    return [k for _, k in sorted(out)]


def _reference_hot_scc_culprits(links, hot_edges):
    adj = defaultdict(set)
    radj = defaultdict(set)
    nodes = set()
    for es, ed, _v, _al in links:
        adj[es].add(ed)
        radj[ed].add(es)
        nodes.add(es)
        nodes.add(ed)
    if not nodes:
        return []
    seen = set()
    order = []
    for start in nodes:
        if start in seen:
            continue
        stack = [(start, iter(adj[start]))]
        seen.add(start)
        while stack:
            u, it_nb = stack[-1]
            nxt = next(it_nb, None)
            if nxt is None:
                order.append(u)
                stack.pop()
            elif nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(adj[nxt])))
    comp_id = {}
    hot_sccs = set()
    cid = 0
    for start in reversed(order):
        if start in comp_id:
            continue
        comp = []
        stack = [start]
        comp_id[start] = cid
        while stack:
            u = stack.pop()
            comp.append(u)
            for nxt in radj[u]:
                if nxt not in comp_id:
                    comp_id[nxt] = cid
                    stack.append(nxt)
        if (len(comp) >= 2 or start in adj[start]) and (set(comp) & hot_edges):
            hot_sccs.add(cid)
        cid += 1
    if not hot_sccs:
        return []
    by_level = {2: set(), 1: set(), 0: set()}
    for es, ed, v, al in links:
        cs = comp_id.get(es)
        if cs is not None and cs == comp_id.get(ed) and cs in hot_sccs:
            by_level[al].add(v)
    for lvl in (2, 1, 0):
        if by_level[lvl]:
            return sorted(by_level[lvl])
    return []


def _reference_balance_sweep_seeds(
    n_edges,
    base_ndiv,
    edge_len,
    cell_ids,
    cell_vols,
    cell_rails,
    cell_rail_pairs,
    cell_sides,
    cell_nlmin,
    max_rounds=80,
    max_cap=600,
):
    active = {cid: i for i, cid in enumerate(cell_ids)}
    vol_map = {cid: cell_vols[i] for i, cid in enumerate(cell_ids)}
    dropped_cells = []
    dropped_sides = []
    dropped_rails = []
    iterations = 0

    for cid in list(active):
        idx = active[cid]
        bad_f = []
        for f_, b, t in cell_sides[idx]:
            sb, st = set(b), set(t)
            if sb and st and (sb < st or st < sb):
                bad_f.append(f_)
        if bad_f:
            dropped_cells.append(cid)
            dropped_sides.append(sorted(set(bad_f)))
            dropped_rails.append([])
            del active[cid]

    ndiv = list(base_ndiv)

    def total(ch):
        return sum(ndiv[e] for e in ch)

    def lift(ch, target):
        ch = list(ch)
        rem = target - total(ch)
        if rem <= 0:
            return
        if len(ch) == 1:
            ndiv[ch[0]] += rem + (rem % 2)
            return
        if rem > 4 * len(ch):
            lens = [max(float(edge_len[e]), 1e-12) for e in ch]
            ltot = sum(lens)
            for e, le in zip(ch, lens):
                add = int(target * le / ltot) - ndiv[e]
                if add >= 2:
                    ndiv[e] += add - (add % 2)
        while total(ch) < target:
            e = max(ch, key=lambda e: edge_len[e] / ndiv[e])
            ndiv[e] += 2

    while True:
        ndiv[:] = base_ndiv

        hist_ndiv = []
        hist_links = []
        lifting = set()
        for _ in range(max_rounds):
            hist_ndiv.append(list(ndiv))
            lifting = set()
            lift_s = defaultdict(set)
            lift_r = defaultdict(set)
            lifted_edges = defaultdict(set)
            amplifiers = set()
            amp_edges = defaultdict(set)
            it_links = []
            for cid, idx in active.items():
                rails = cell_rails[idx]
                if rails:
                    best_r = max(rails, key=total)
                    tr = max(total(best_r), cell_nlmin[idx])
                    for r in rails:
                        if total(r) < tr:
                            lift(r, tr)
                            lifting.add(cid)
                            lift_r[cid].add(tuple(r))
                            lifted_edges[cid].update(r)
                            if total(best_r) == tr:
                                al = 2 if len(best_r) > len(r) else (1 if len(best_r) >= 2 else 0)
                                for es in best_r:
                                    for ed in r:
                                        it_links.append((es, ed, cid, al))
                                if al == 2:
                                    amplifiers.add(cid)
                                    amp_edges[cid].update(r)
                for r1, r2 in cell_rail_pairs[idx]:
                    t1, t2 = total(r1), total(r2)
                    if t1 != t2:
                        src_, dst_ = (r1, r2) if t1 > t2 else (r2, r1)
                        lift(dst_, max(t1, t2))
                        lifting.add(cid)
                        lifted_edges[cid].update(dst_)
                        al = 2 if len(src_) > len(dst_) else (1 if len(src_) >= 2 else 0)
                        for es in src_:
                            for ed in dst_:
                                it_links.append((es, ed, cid, al))
                        if al == 2:
                            amplifiers.add(cid)
                            amp_edges[cid].update(dst_)
                for f_, b, t in cell_sides[idx]:
                    tb, tt = total(b), total(t)
                    if tb != tt:
                        src_, dst_ = (b, t) if tb > tt else (t, b)
                        lift(dst_, max(tb, tt))
                        lifting.add(cid)
                        lift_s[cid].add(f_)
                        lifted_edges[cid].update(dst_)
                        al = 2 if len(src_) > len(dst_) else (1 if len(src_) >= 2 else 0)
                        for es in src_:
                            for ed in dst_:
                                it_links.append((es, ed, cid, al))
                        if al == 2:
                            amplifiers.add(cid)
                            amp_edges[cid].update(dst_)
            hist_links.append(it_links)
            iterations += 1
            if not lifting:
                break
            if max(ndiv, default=0) > max_cap:
                break
        if not lifting:
            break
        mid_idx = len(hist_ndiv) // 2
        ref_ndiv = hist_ndiv[mid_idx] if hist_ndiv else list(base_ndiv)
        growth = {e: ndiv[e] - ref_ndiv[e] for e in range(n_edges)}
        max_g = max(growth.values(), default=0)
        hot_edges = {e for e, g in growth.items() if g >= max(2, 0.5 * max_g)}
        tail_links = [lnk for batch in hist_links[mid_idx:] for lnk in batch]
        culprits = _reference_hot_scc_culprits(tail_links, hot_edges)
        if not culprits:
            culprits = sorted(v for v in amplifiers if amp_edges[v] & hot_edges)
        if not culprits:
            culprits = sorted(amplifiers)
        if not culprits:
            culprits = sorted(v for v in lifting if lifted_edges[v] & hot_edges) or sorted(lifting)
        v = min(culprits, key=lambda c: vol_map[c])
        dropped_cells.append(v)
        dropped_sides.append(sorted(lift_s[v]))
        dropped_rails.append([list(r) for r in sorted(lift_r[v])])
        del active[v]

    return {
        "ndiv": ndiv,
        "dropped_cells": dropped_cells,
        "dropped_sides": dropped_sides,
        "dropped_rails": dropped_rails,
        "iterations": iterations,
    }


# ---------------------------------------------------------------------------
# 1. extract_cell_topology
# ---------------------------------------------------------------------------


def test_extract_cell_topology_box():
    box = cad.make_box(2.0, 4.0, 6.0)
    topo, edge_handles = cad.extract_cell_topology([box])

    assert topo["schema"] == "ada.hexpipe/cell-topology@1"
    assert len(topo["vertices"]) == 8
    assert len(topo["edges"]) == 12
    assert len(topo["faces"]) == 6
    assert len(topo["cells"]) == 1
    assert set(edge_handles.keys()) == set(range(12))

    # Vertex ids dense 0..7
    assert [v["id"] for v in topo["vertices"]] == list(range(8))

    # Every edge is a line, verts ordered close to start/end, handle matches edge_samples
    for e in topo["edges"]:
        assert e["kind"] == "line"
        assert len(e["verts"]) == 2
        v0 = np.asarray(topo["vertices"][e["verts"][0]]["p"], float)
        v1 = np.asarray(topo["vertices"][e["verts"][1]]["p"], float)
        assert np.linalg.norm(v0 - np.asarray(e["start"], float)) <= np.linalg.norm(v1 - np.asarray(e["start"], float))
        assert e["length"] == pytest.approx(np.linalg.norm(v1 - v0), rel=1e-9)
        pts = np.asarray(cad.edge_samples(edge_handles[e["id"]], 3)[0], float)
        assert pts[0] == pytest.approx(e["start"], abs=1e-9)
        assert pts[1] == pytest.approx(e["mid"], abs=1e-9)
        assert pts[2] == pytest.approx(e["end"], abs=1e-9)

    # Every face is planar with exact unit normal and no "normals" key
    for f in topo["faces"]:
        assert f["surface"] == "plane"
        assert "normals" not in f
        assert "normal" in f
        assert f["point"] == f["centroid"]
        assert np.linalg.norm(f["normal"]) == pytest.approx(1.0, abs=1e-12)
        assert len(f["edges"]) == 4

    cell = topo["cells"][0]
    assert cell["id"] == 0
    assert cell["volume"] == pytest.approx(48.0, rel=1e-9)
    assert cell["centroid"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert cell["bbox"] == pytest.approx([-1.0, -2.0, -3.0, 1.0, 2.0, 3.0], abs=1e-9)
    assert len(cell["faces"]) == 6
    assert set(cell["probes"].keys()) == {str(fid) for fid in cell["faces"]}
    for pair in cell["probes"].values():
        assert len(pair) == 2
        assert pair[0] != pair[1]  # one side inside, one side outside


def test_extract_cell_topology_two_fused_boxes():
    b1 = _translate(cad.make_box(2.0, 2.0, 2.0), -1.0, 0.0, 0.0)
    b2 = _translate(cad.make_box(2.0, 2.0, 2.0), 1.0, 0.0, 0.0)
    fused, _idx = cad.general_fuse([b1, b2])
    assert len(fused) == 2

    topo_mt, eh_mt = cad.extract_cell_topology(fused, ids=[101, 202], threads=4)
    topo_st, eh_st = cad.extract_cell_topology(fused, ids=[101, 202], threads=1)

    assert topo_mt == topo_st
    assert set(eh_mt.keys()) == set(eh_st.keys())

    # Shared interface deduplicated: 12 verts, 20 edges, 11 faces
    assert len(topo_mt["vertices"]) == 12
    assert len(topo_mt["edges"]) == 20
    assert len(topo_mt["faces"]) == 11
    assert len(topo_mt["cells"]) == 2
    assert [c["id"] for c in topo_mt["cells"]] == [101, 202]

    f0 = set(topo_mt["cells"][0]["faces"])
    f1 = set(topo_mt["cells"][1]["faces"])
    shared = f0 & f1
    assert len(shared) == 1
    sfid = next(iter(shared))

    # Shared face probes must oppose each other across the two cells
    p0 = topo_mt["cells"][0]["probes"][str(sfid)]
    p1 = topo_mt["cells"][1]["probes"][str(sfid)]
    assert p0[0] != p0[1]
    assert p1 == [not p0[0], not p0[1]]


def test_extract_cell_topology_cylinder_and_shared_curved_face():
    cyl = cad.make_cylinder(3.0, 10.0)
    topo, edge_handles = cad.extract_cell_topology([cyl], normal_samples=8)

    assert len(topo["cells"]) == 1
    assert topo["cells"][0]["volume"] == pytest.approx(math.pi * 9.0 * 10.0, rel=1e-6)
    assert set(edge_handles.keys()) == {e["id"] for e in topo["edges"]}

    kinds = sorted(f["surface"] for f in topo["faces"])
    assert kinds == ["cylinder", "plane", "plane"]

    cyl_faces = [f for f in topo["faces"] if f["surface"] == "cylinder"]
    assert len(cyl_faces) == 1
    cf = cyl_faces[0]
    assert "normals" in cf
    assert 1 <= len(cf["normals"]) <= 8
    assert cf["normal"] == cf["normals"][0]
    for n in cf["normals"]:
        assert np.linalg.norm(n) == pytest.approx(1.0, abs=1e-9)
        assert abs(n[2]) < 1e-6  # radial normals on Z-aligned cylinder

    circle_edges = [e for e in topo["edges"] if e["kind"] == "circle"]
    assert len(circle_edges) == 2

    # Planar caps have opposite probes [True, False] or [False, True]
    for f in topo["faces"]:
        if f["surface"] == "plane":
            pr = topo["cells"][0]["probes"][str(f["id"])]
            assert pr[0] != pr[1]

    # Box + overlapping cylinder fused -> 2 conformal cells sharing a curved cylindrical face
    box = _translate(cad.make_box(10.0, 10.0, 5.0), 0.0, 0.0, 2.5)
    cyl_in = cad.make_cylinder(2.0, 5.0)
    cells, _ = cad.general_fuse([box, cyl_in])
    assert len(cells) == 2
    topo2, _ = cad.extract_cell_topology(cells, normal_samples=6, threads=2)
    topo2_st, _ = cad.extract_cell_topology(cells, normal_samples=6, threads=1)
    assert topo2 == topo2_st
    shared = set(topo2["cells"][0]["faces"]) & set(topo2["cells"][1]["faces"])
    shared_cyl = [fid for fid in shared if topo2["faces"][fid]["surface"] == "cylinder"]
    assert len(shared_cyl) == 1
    sfid = shared_cyl[0]
    p0 = topo2["cells"][0]["probes"][str(sfid)]
    p1 = topo2["cells"][1]["probes"][str(sfid)]
    assert len(p0) == 2 and len(p1) == 2


def _assert_flat_faces_probed_right(topo):
    """For convex cells: the solid lies on the side of each flat face that faces the cell's centre."""
    checked = 0
    for cell in topo["cells"]:
        centre = (np.array(cell["bbox"][:3]) + np.array(cell["bbox"][3:])) / 2.0
        for fid in cell["faces"]:
            face = topo["faces"][fid]
            if face["surface"] != "plane":
                continue
            along_is_inside = bool(np.dot(face["normal"], centre - np.array(face["centroid"])) > 0.0)
            assert cell["probes"][str(fid)] == [along_is_inside, not along_is_inside]
            checked += 1
    return checked


@pytest.mark.parametrize("offset", [0.0, 100.0])
@pytest.mark.parametrize("side", [1.0, 1e-3, 5e-4, 1e-4, 1e-5])
def test_cell_topology_probes_of_small_cubes(side, offset):
    cube = _translate(cad.make_box(side, side, side), offset, -offset, offset)
    topo, _ = cad.extract_cell_topology([cube])
    assert _assert_flat_faces_probed_right(topo) == 6


# The last two are far from the origin for their size, where the curved face is the hard one.
@pytest.mark.parametrize("size, offset", [(1.0, 0.0), (1e-4, 0.0), (1e-5, 0.0), (1e-5, 1e4), (5e-6, 100.0)])
def test_cell_topology_probes_of_small_cylinders(size, offset):
    cyl = _translate(cad.make_cylinder(size / 2.0, size), offset, 2.0 * offset, -offset)
    topo, _ = cad.extract_cell_topology([cyl])
    assert _assert_flat_faces_probed_right(topo) == 2


@pytest.mark.parametrize("side", [1.0, 5e-4, 1e-4, 1e-5])
def test_cell_topology_probes_of_small_cells_sharing_a_face(side):
    boxes = [_translate(cad.make_box(side, side, side), x * side, 0.0, 0.0) for x in (0.0, 1.0)]
    cells, _ = cad.general_fuse(boxes)
    topo, _ = cad.extract_cell_topology(cells)
    assert _assert_flat_faces_probed_right(topo) == 12

    (shared,) = set(topo["cells"][0]["faces"]) & set(topo["cells"][1]["faces"])
    first, second = (cell["probes"][str(shared)] for cell in topo["cells"])
    assert first == second[::-1]


def test_cell_topology_probes_of_a_thin_cell():
    topo, _ = cad.extract_cell_topology([cad.make_box(1.0, 1.0, 5e-4)])
    assert _assert_flat_faces_probed_right(topo) == 6


def test_cell_topology_probes_with_a_small_step():
    # A small step on a large cell needs the smaller tolerance as well.
    topo, _ = cad.extract_cell_topology([cad.make_box(1.0, 1.0, 1e-5)], probe_rel=1e-8)
    assert _assert_flat_faces_probed_right(topo) == 6


@pytest.mark.parametrize("radius, samples", [(1.0, 0), (2.5e-7, 16)])
def test_cell_topology_face_without_a_normal_has_no_normal_key(radius, samples):
    # No normal is sampled when none is asked for, or when the face is too small to be meshed.
    # Such a face has no side to step to, and the missing key tells it from a probed one.
    topo, _ = cad.extract_cell_topology([cad.make_cylinder(radius, 2.0 * radius)], normal_samples=samples)
    (curved,) = [f for f in topo["faces"] if f["surface"] == "cylinder"]
    assert "normal" not in curved and "normals" not in curved
    along, against = topo["cells"][0]["probes"][str(curved["id"])]
    assert along == against
    assert _assert_flat_faces_probed_right(topo) == 2


def _rotated_and_moved(shape, angle: float, offset: float):
    c, s = math.cos(angle), math.sin(angle)
    matrix = [c, -s * c, s * s, offset, s, c * c, -c * s, -offset, 0.0, s, c, 0.5 * offset]
    return cad.transform(shape, matrix, True)


@pytest.mark.parametrize("probe_rel", [0.0, 1e-18])
@pytest.mark.parametrize("side", [1e-4, 3e-3, 1.0, 50.0])
def test_cell_topology_probes_without_a_step_are_on_the_face(side, probe_rel):
    # Without a step, or with one lost in the coordinates, both probes are the centroid itself. It is
    # on the face, although it is rounded.
    boxes = [
        _rotated_and_moved(cad.make_box(side, 1.3 * side, 0.7 * side), 0.3 + 0.37 * i, 3.1 * i * side)
        for i in range(12)
    ]
    topo, _ = cad.extract_cell_topology(boxes, probe_rel=probe_rel)
    probes = [pair for cell in topo["cells"] for pair in cell["probes"].values()]
    assert probes == [[True, True]] * 72


@pytest.mark.parametrize("width, radius", [(1.5e-3, 2.0), (2e-3, 4.25), (3e-3, 9.5)])
def test_cell_topology_centroid_just_off_a_face_without_a_normal(width, radius):
    # A block with one side hollowed by a wide cylinder: the centroid of that face is about 4e-8
    # outside the solid, which is still on the face within 1e-7.
    tool = _translate(cad.make_cylinder(radius, 0.02), 0.0, -radius, -0.01)
    cell = cad.boolean("DIFFERENCE", cad.make_box(width, 2.0 * width, width), tool)
    topo, _ = cad.extract_cell_topology([cell], normal_samples=0)
    (curved,) = [f for f in topo["faces"] if f["surface"] == "cylinder"]
    assert "normal" not in curved
    x, y, _z = curved["centroid"]
    assert 3e-8 < radius - math.hypot(x, y + radius) < 5e-8
    assert topo["cells"][0]["probes"][str(curved["id"])] == [True, True]
    assert _assert_flat_faces_probed_right(topo) == 5


def test_extract_cell_topology_empty_and_validation():
    topo, eh = cad.extract_cell_topology([])
    assert topo == {
        "schema": "ada.hexpipe/cell-topology@1",
        "vertices": [],
        "edges": [],
        "faces": [],
        "cells": [],
    }
    assert eh == {}

    with pytest.raises(ValueError):
        cad.extract_cell_topology([cad.make_box(1, 1, 1)], ids=[1, 2])


# ---------------------------------------------------------------------------
# 2. classify_points_batch
# ---------------------------------------------------------------------------


def test_classify_points_batch_parity():
    solids = [
        cad.make_box(2.0, 2.0, 2.0),
        _translate(cad.make_box(4.0, 2.0, 2.0), 10.0, 0.0, 0.0),
        cad.make_cylinder(2.0, 5.0),
        cad.make_sphere(3.0),
    ]
    pts_lists = [
        np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [-0.5, 0.5, -0.5]],
            dtype=np.float64,
        ),
        np.array([[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        np.array(
            [[0.0, 0.0, 2.5], [2.0, 0.0, 2.5], [0.0, 0.0, -1.0], [1.0, 1.0, 1.0]],
            dtype=np.float64,
        ),
        np.zeros((0, 3), dtype=np.float64),
    ]

    res_mt = cad.classify_points_batch(solids, pts_lists, tol=1e-7, threads=4)
    res_st = cad.classify_points_batch(solids, pts_lists, tol=1e-7, threads=1)

    assert len(res_mt) == len(solids)
    for i, (solid, pts) in enumerate(zip(solids, pts_lists)):
        assert res_mt[i].dtype == np.int8
        assert res_mt[i].shape == (len(pts),)
        np.testing.assert_array_equal(res_mt[i], res_st[i])
        clf = cad.SolidClassifier(solid)
        expected = np.asarray(clf.states(pts.tolist(), 1e-7), dtype=np.int8)
        np.testing.assert_array_equal(res_mt[i], expected)

    # Check exact TopAbs_State values on the unit box: IN=0, ON=2, OUT=1, IN=0
    assert res_mt[0].tolist() == [0, 2, 1, 0]

    with pytest.raises(ValueError):
        cad.classify_points_batch(solids[:2], pts_lists[:1])


# ---------------------------------------------------------------------------
# 3. balance_sweep_seeds
# ---------------------------------------------------------------------------


def test_balance_sweep_seeds_normal_chains():
    # Two cells sharing rail edge 1 and side cap edges; requires rail lifting, nlmin, and bulk proportional lift.
    n_edges = 8
    base_ndiv = [2, 2, 2, 2, 2, 2, 2, 2]
    edge_len = [1.0, 1.0, 1.0, 3.0, 1.0, 2.0, 1.5, 0.5]
    cell_ids = [10, 20]
    cell_vols = [5.0, 8.0]
    cell_rails = [
        [[0], [1]],
        [[1], [2]],
    ]
    cell_rail_pairs = [
        [],
        [([2], [3, 4])],
    ]
    cell_sides = [
        [(100, [5], [6, 7])],
        [(200, [6, 7], [5])],
    ]
    cell_nlmin = [26, 4]  # triggers bulk proportional lift on [3, 4] (rem > 4 * 2)

    got = cad.balance_sweep_seeds(
        n_edges,
        base_ndiv,
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
    )
    ref = _reference_balance_sweep_seeds(
        n_edges,
        base_ndiv,
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
    )

    assert got == ref
    assert got["dropped_cells"] == []
    assert got["ndiv"][0] == 26
    assert got["ndiv"][1] == 26
    assert got["ndiv"][2] == 26
    assert got["ndiv"][3] + got["ndiv"][4] == 26


def test_balance_sweep_seeds_strict_subset_side_dropped():
    # Cell 0 has an impossible side face where bottom {0} is a strict subset of top {0, 1}.
    # Cell 1 is healthy and shares edge 1. Cell 0 must be dropped upfront without poisoning Cell 1.
    n_edges = 4
    base_ndiv = [4, 4, 4, 4]
    edge_len = [1.0, 1.0, 1.0, 1.0]
    cell_ids = [7, 8]
    cell_vols = [
        100.0,
        1.0,
    ]  # cell 0 is much larger, still dropped immediately in pre-pass
    cell_rails = [[[2], [3]], [[2], [3]]]
    cell_rail_pairs = [[], []]
    cell_sides = [
        [(55, [0], [0, 1])],
        [(66, [1], [3])],
    ]
    cell_nlmin = [4, 4]

    got = cad.balance_sweep_seeds(
        n_edges,
        base_ndiv,
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
    )
    ref = _reference_balance_sweep_seeds(
        n_edges,
        base_ndiv,
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
    )

    assert got == ref
    assert got["dropped_cells"] == [7]
    assert got["dropped_sides"] == [[55]]
    assert got["dropped_rails"] == [[]]
    assert got["ndiv"] == [4, 4, 4, 4]


def test_balance_sweep_seeds_3cell_amplifying_cycle_picks_scc_culprit():
    # 3-cell amplifying feedback cycle on edges 0, 1, 2 + dummy extra edge 3:
    #   Cell 10: side [0, 3] <-> [1]  (amp_level 2: 2 edges -> 1 edge)
    #   Cell 20: side [1] <-> [2]     (1:1)
    #   Cell 30: side [2] <-> [0]     (1:1)
    # Plus an innocent downstream cell 40 (TINY volume!) that merely inherits edge 1 -> edge 4:
    #   Cell 40: side [1] <-> [4]     (downstream, NOT in the SCC!)
    # Even though Cell 40 has the smallest volume, SCC must isolate the cycle and pick Cell 10
    # (the only amp_level=2 cell in the hot SCC), NEVER Cell 40.
    n_edges = 6
    base_ndiv = [2, 2, 2, 2, 2, 2]
    edge_len = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    cell_ids = [10, 20, 30, 40]
    cell_vols = [50.0, 20.0, 30.0, 0.01]  # downstream cell 40 has tiny volume
    cell_rails = [[[5]], [[5]], [[5]], [[5]]]
    cell_rail_pairs = [[], [], [], []]
    cell_sides = [
        [(101, [0, 3], [1])],
        [(201, [1], [2])],
        [(301, [2], [0])],
        [(401, [1], [4])],
    ]
    cell_nlmin = [2, 2, 2, 2]

    got = cad.balance_sweep_seeds(
        n_edges,
        base_ndiv,
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
    )
    ref = _reference_balance_sweep_seeds(
        n_edges,
        base_ndiv,
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
    )

    assert got == ref
    assert got["dropped_cells"] == [10]
    assert 40 not in got["dropped_cells"]
    assert got["dropped_sides"] == [[101]]


# ---------------------------------------------------------------------------
# 4. vt_on_segment_batch
# ---------------------------------------------------------------------------


def test_vt_on_segment_batch_parity_random_and_collinear():
    rng = np.random.default_rng(42)
    base_pts = rng.uniform(-10.0, 10.0, size=(450, 3))

    # Inject collinear interior points along several segments, plus near-boundary points
    tol = 1e-3
    extra = []
    # Segment 0 -> 1: inject 15 points along the line in shuffled order with tiny perpendicular offsets
    p0, p1 = base_pts[0], base_pts[1]
    d = p1 - p0
    u = d / np.linalg.norm(d)
    perp = np.cross(u, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(u, np.array([0.0, 1.0, 0.0]))
    perp /= np.linalg.norm(perp)
    for frac in [0.85, 0.15, 0.5, 0.25, 0.75, 0.05, 0.95]:
        extra.append(p0 + frac * d + (0.2 * tol) * perp)
    # Near-tolerance boundary points (strictly inside vs strictly outside)
    extra.append(p0 + 0.33 * d + (0.95 * tol) * perp)
    extra.append(p0 + 0.66 * d + (1.05 * tol) * perp)
    # Endpoints (t == 0 and t == L should NOT be reported)
    extra.append(p0.copy())
    extra.append(p1.copy())
    # Exact tie in t to verify secondary sort by k ascending
    extra.append(p0 + 0.4 * d + (0.1 * tol) * perp)
    extra.append(p0 + 0.4 * d - (0.1 * tol) * perp)
    # Fill remaining to reach 500 points
    while len(base_pts) + len(extra) < 500:
        s_idx = int(rng.integers(0, 50))
        e_idx = int(rng.integers(50, 100))
        frac = float(rng.uniform(0.05, 0.95))
        extra.append(base_pts[s_idx] + frac * (base_pts[e_idx] - base_pts[s_idx]))

    rep = np.vstack([base_pts, np.asarray(extra, dtype=np.float64)])
    assert rep.shape == (500, 3)

    # Build 200 segments: the special one, degenerate (s == e), random pairs, and axis-aligned
    seg_list = [[0, 1], [1, 0], [0, 0]]
    for _ in range(197):
        seg_list.append([int(rng.integers(0, len(rep))), int(rng.integers(0, len(rep)))])
    segs = np.asarray(seg_list, dtype=np.int32)

    got = cad.vt_on_segment_batch(rep, segs, tol)
    expected = [_reference_on_segment(rep, int(s), int(e), tol) for s, e in segs]

    assert got == expected
    assert len(got[0]) >= 10  # collinear interior points found and ordered along segment
    assert got[2] == []  # s == e


def test_vt_on_segment_batch_small_anisotropic_and_empty():
    # Small point set (direct scan path, V <= 64)
    rep_small = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [2.0, 1e-5, 0.0],
            [7.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    segs_small = np.array([[0, 1], [1, 0]], dtype=np.int32)
    assert cad.vt_on_segment_batch(rep_small, segs_small, 1e-3) == [[3, 2], [2, 3]]

    # Anisotropic long thin geometry (1000 x 0.1 x 0.1)
    rng = np.random.default_rng(7)
    rep_thin = np.column_stack([rng.uniform(0, 1000, 120), rng.uniform(0, 0.1, 120), rng.uniform(0, 0.1, 120)])
    rep_thin[0] = [0.0, 0.05, 0.05]
    rep_thin[1] = [1000.0, 0.05, 0.05]
    rep_thin[2] = [500.0, 0.05, 0.05]
    segs_thin = np.array([[0, 1], [0, 2], [2, 1]], dtype=np.int32)
    got_thin = cad.vt_on_segment_batch(rep_thin, segs_thin, 0.01)
    exp_thin = [_reference_on_segment(rep_thin, int(s), int(e), 0.01) for s, e in segs_thin]
    assert got_thin == exp_thin

    # Empty inputs and tol <= 0
    assert cad.vt_on_segment_batch(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.int32), 1e-3) == []
    assert cad.vt_on_segment_batch(rep_small, np.zeros((0, 2), dtype=np.int32), 1e-3) == []
    assert cad.vt_on_segment_batch(rep_small, segs_small, 0.0) == [[], []]


# ---------------------------------------------------------------------------
# 5. extract_mesh_skin
# ---------------------------------------------------------------------------


def _make_hex_grid(nx: int, ny: int, nz: int, one_based: bool = False):
    offset = 1 if one_based else 0
    xs = np.arange(nx + 1, dtype=np.float64)
    ys = np.arange(ny + 1, dtype=np.float64)
    zs = np.arange(nz + 1, dtype=np.float64)
    pts = []
    if one_based:
        pts.append([np.nan, np.nan, np.nan])
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                pts.append([xs[i], ys[j], zs[k]])
    nodes = np.asarray(pts, dtype=np.float64)

    def nid(i: int, j: int, k: int) -> int:
        return offset + (k * (ny + 1) + j) * (nx + 1) + i

    hexes = []
    cids = []
    cid = 100
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                hexes.append(
                    [
                        nid(i, j, k),
                        nid(i + 1, j, k),
                        nid(i + 1, j + 1, k),
                        nid(i, j + 1, k),
                        nid(i, j, k + 1),
                        nid(i + 1, j, k + 1),
                        nid(i + 1, j + 1, k + 1),
                        nid(i, j + 1, k + 1),
                    ]
                )
                cids.append(cid)
                cid += 1
    return nodes, np.asarray(hexes, dtype=np.int64), np.asarray(cids, dtype=np.int64)


def test_extract_mesh_skin_single_hex_and_2x2x2_grid():
    # Single unit hex with 1-based node indexing (row 0 is dummy NaN).
    nodes1, hex1, cids1 = _make_hex_grid(1, 1, 1, one_based=True)
    empty_w = np.zeros((0, 6), dtype=np.int64)
    empty_wc = np.zeros(0, dtype=np.int64)

    res1 = cad.extract_mesh_skin(nodes1, hex1, cids1, empty_w, empty_wc)
    assert res1["centres"].shape == (6, 3)
    assert res1["normals"].shape == (6, 3)
    assert res1["owners"].shape == (6,)
    assert np.all(res1["owners"] == 100)
    assert res1["skin_area"] == pytest.approx(6.0, rel=1e-12)
    # Every normal must be unit length and point outward from cube center (0.5, 0.5, 0.5).
    norms1 = np.linalg.norm(res1["normals"], axis=1)
    np.testing.assert_allclose(norms1, 1.0, atol=1e-12)
    outward1 = np.einsum("ij,ij->i", res1["centres"] - 0.5, res1["normals"])
    np.testing.assert_allclose(outward1, 0.5, atol=1e-12)

    # 2x2x2 shared-face hex grid: 8 unit cubes -> 24 exterior faces, internal faces cancel.
    nodes8, hex8, cids8 = _make_hex_grid(2, 2, 2, one_based=False)
    res8 = cad.extract_mesh_skin(nodes8, hex8, cids8, empty_w, empty_wc)
    assert res8["centres"].shape == (24, 3)
    assert res8["normals"].shape == (24, 3)
    assert res8["owners"].shape == (24,)
    assert res8["skin_area"] == pytest.approx(24.0, rel=1e-12)
    norms8 = np.linalg.norm(res8["normals"], axis=1)
    np.testing.assert_allclose(norms8, 1.0, atol=1e-12)
    # Every skin face centre lies on one of the 6 outer planes (coord == 0 or 2),
    # and its normal points strictly away from the grid centre (1, 1, 1).
    outward8 = np.einsum("ij,ij->i", res8["centres"] - 1.0, res8["normals"])
    np.testing.assert_allclose(outward8, 1.0, atol=1e-12)
    assert set(res8["owners"].tolist()) == set(cids8.tolist())


def test_extract_mesh_skin_wedges_and_validation():
    # Two right-triangular prisms sharing their diagonal quad face -> forms a unit cube [0,1]^3.
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    wedges = np.array(
        [
            [0, 1, 2, 4, 5, 6],
            [0, 2, 3, 4, 6, 7],
        ],
        dtype=np.int64,
    )
    wcids = np.array([10, 20], dtype=np.int64)
    empty_h = np.zeros((0, 8), dtype=np.int64)
    empty_hc = np.zeros(0, dtype=np.int64)

    res = cad.extract_mesh_skin(nodes, empty_h, empty_hc, wedges, wcids)
    # Shared diagonal quad cancels: 4 outer quads + 4 outer tris = 8 skin faces, total area = 6.0.
    assert res["centres"].shape == (8, 3)
    assert res["normals"].shape == (8, 3)
    assert res["owners"].shape == (8,)
    assert res["skin_area"] == pytest.approx(6.0, rel=1e-12)
    np.testing.assert_allclose(np.linalg.norm(res["normals"], axis=1), 1.0, atol=1e-12)
    outward = np.einsum("ij,ij->i", res["centres"] - 0.5, res["normals"])
    np.testing.assert_allclose(outward, 0.5, atol=1e-12)
    assert set(res["owners"].tolist()) == {10, 20}

    # Empty mesh
    res_empty = cad.extract_mesh_skin(
        nodes,
        empty_h,
        empty_hc,
        np.zeros((0, 6), dtype=np.int64),
        np.zeros(0, dtype=np.int64),
    )
    assert res_empty["centres"].shape == (0, 3)
    assert res_empty["normals"].shape == (0, 3)
    assert res_empty["owners"].shape == (0,)
    assert res_empty["skin_area"] == 0.0

    # Out-of-bounds node index raises IndexError (std::out_of_range)
    bad_wedge = np.array([[0, 1, 2, 4, 5, 99]], dtype=np.int64)
    with pytest.raises(IndexError):
        cad.extract_mesh_skin(nodes, empty_h, empty_hc, bad_wedge, np.array([1], dtype=np.int64))


# ---------------------------------------------------------------------------
# 6. solve_laplace
# ---------------------------------------------------------------------------


def _build_grid_laplace(nx: int, ny: int):
    """Build interior 5-point graph Laplacian for an (nx+2) x (ny+2) grid with Dirichlet boundary."""
    n_int = nx * ny
    edges_ii = []
    edges_ib = []
    deg = np.zeros(n_int, dtype=np.float64)
    bnd_map: dict[tuple[int, int], int] = {}
    bnd_coords = []

    def bnd_id(gx: int, gy: int) -> int:
        key = (gx, gy)
        if key not in bnd_map:
            bnd_map[key] = len(bnd_coords)
            bnd_coords.append((gx / (nx + 1.0), gy / (ny + 1.0)))
        return bnd_map[key]

    def iid(ix: int, iy: int) -> int:
        return iy * nx + ix

    for iy in range(ny):
        for ix in range(nx):
            u = iid(ix, iy)
            deg[u] = 4.0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx_, ny_ = ix + dx, iy + dy
                if 0 <= nx_ < nx and 0 <= ny_ < ny:
                    v = iid(nx_, ny_)
                    if u < v:
                        edges_ii.append((u, v))
                else:
                    edges_ib.append((u, bnd_id(nx_ + 1, ny_ + 1)))

    bc = np.asarray(bnd_coords, dtype=np.float64)
    # 3 RHS columns: linear harmonic, quadratic harmonic (x^2 - y^2), and constant zero
    rhs_b = np.column_stack(
        [
            2.0 * bc[:, 0] - 3.0 * bc[:, 1] + 1.0,
            bc[:, 0] ** 2 - bc[:, 1] ** 2,
            np.zeros(len(bc)),
        ]
    )
    return (
        n_int,
        np.asarray(edges_ii, dtype=np.int64).reshape(-1, 2),
        np.asarray(edges_ib, dtype=np.int64).reshape(-1, 2),
        deg,
        rhs_b,
    )


def _reference_dense_laplace(n_int, edges_ii, edges_ib, deg, rhs_b):
    A = np.diag(deg.astype(np.float64))
    if len(edges_ii):
        np.add.at(A, (edges_ii[:, 0], edges_ii[:, 1]), -1.0)
        np.add.at(A, (edges_ii[:, 1], edges_ii[:, 0]), -1.0)
    b = np.zeros((n_int, rhs_b.shape[1]), dtype=np.float64)
    if len(edges_ib):
        np.add.at(b, edges_ib[:, 0], rhs_b[edges_ib[:, 1]])
    return np.linalg.solve(A, b)


def test_solve_laplace_small_cholesky_and_large_pcg():
    # Small system: n_int = 16 (4x4 interior grid) -> dense Cholesky path
    n_s, eii_s, eib_s, deg_s, rhs_s = _build_grid_laplace(4, 4)
    got_s = cad.solve_laplace(n_s, eii_s, eib_s, deg_s, rhs_s)
    ref_s = _reference_dense_laplace(n_s, eii_s, eib_s, deg_s, rhs_s)
    assert got_s.shape == (16, 3)
    np.testing.assert_allclose(got_s, ref_s, atol=1e-12)

    # Large system: n_int = 400 (20x20 interior grid) -> CSR Jacobi-PCG path
    n_l, eii_l, eib_l, deg_l, rhs_l = _build_grid_laplace(20, 20)
    got_l = cad.solve_laplace(n_l, eii_l, eib_l, deg_l, rhs_l, tol=1e-10)
    ref_l = _reference_dense_laplace(n_l, eii_l, eib_l, deg_l, rhs_l)
    assert got_l.shape == (400, 3)
    np.testing.assert_allclose(got_l, ref_l, atol=1e-9)

    # Skinny ill-conditioned 1D strip: n_int = 120 (120x1)
    n_1d, eii_1d, eib_1d, deg_1d, rhs_1d = _build_grid_laplace(120, 1)
    got_1d = cad.solve_laplace(n_1d, eii_1d, eib_1d, deg_1d, rhs_1d, tol=1e-11)
    ref_1d = _reference_dense_laplace(n_1d, eii_1d, eib_1d, deg_1d, rhs_1d)
    np.testing.assert_allclose(got_1d, ref_1d, atol=1e-9)

    # Empty n_int = 0 edge case
    got_empty = cad.solve_laplace(
        0,
        np.zeros((0, 2), dtype=np.int64),
        np.zeros((0, 2), dtype=np.int64),
        np.zeros(0, dtype=np.float64),
        np.zeros((0, 3), dtype=np.float64),
    )
    assert got_empty.shape == (0, 3)


# ---------------------------------------------------------------------------
# 7. cap_repair
# ---------------------------------------------------------------------------


def _ref_q2_fast(xs, ys) -> float:
    m = len(xs)
    csum = 0.0
    vals = []
    for i in range(m):
        ip = i - 1
        in_ = 0 if i + 1 == m else i + 1
        ax = xs[i] - xs[ip]
        ay = ys[i] - ys[ip]
        bx = xs[in_] - xs[i]
        by = ys[in_] - ys[i]
        cr = ax * by - ay * bx
        csum += cr
        den = math.hypot(ax, ay) * math.hypot(bx, by)
        vals.append(cr / max(1e-300, den))
    return min(vals) if csum >= 0.0 else min(-v for v in vals)


def test_cap_repair_smoothing_and_flat_quad_split():
    # 1) Distorted 2x2 quad patch on [0, 2] x [0, 2] with movable interior node 4 pushed near (0.05, 0.05).
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [0.0, 1.0],
            [0.05, 0.05],  # interior node (badly distorted)
            [2.0, 1.0],
            [0.0, 2.0],
            [1.0, 2.0],
            [2.0, 2.0],
        ],
        dtype=np.float64,
    )
    quads = np.array(
        [
            [0, 1, 4, 3],
            [1, 2, 5, 4],
            [3, 4, 7, 6],
            [4, 5, 8, 7],
        ],
        dtype=np.int32,
    )
    tris = np.zeros((0, 3), dtype=np.int32)
    fixed = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1], dtype=np.uint8)

    q_before = min(_ref_q2_fast(xy[q, 0].tolist(), xy[q, 1].tolist()) for q in quads)
    assert q_before < 0.2

    res = cad.cap_repair(quads, tris, xy, fixed, qmin=0.4)
    assert res["nsplit"] == 0
    assert res["quads"].shape == (4, 4)
    assert res["tris"].shape == (0, 3)
    assert res["moved"].tolist() == [4]

    xy_new = res["xy"]
    # Boundary nodes must remain unchanged; interior node moves close to (1, 1).
    np.testing.assert_allclose(xy_new[fixed == 1], xy[fixed == 1], atol=0.0)
    q_after = min(_ref_q2_fast(xy_new[q, 0].tolist(), xy_new[q, 1].tolist()) for q in res["quads"])
    assert q_after > 0.9

    # 2) Flat-corner quad with 3 collinear vertices on a fixed boundary -> must split into 2 good triangles.
    xy_flat = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],  # 0-1-2 collinear -> corner 1 has sine = 0.0
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    quads_flat = np.array([[0, 1, 2, 3]], dtype=np.int32)
    fixed_flat = np.ones(4, dtype=np.uint8)

    res_split = cad.cap_repair(quads_flat, tris, xy_flat, fixed_flat, qmin=0.3)
    assert res_split["nsplit"] == 1
    assert res_split["quads"].shape == (0, 4)
    assert res_split["tris"].shape == (2, 3)
    assert res_split["moved"].tolist() == []

    # Best diagonal is (1, 3), yielding triangles (1, 2, 3) and (1, 3, 0), both right isosceles (sin = sqrt(2)/2).
    q_tris = min(_ref_q2_fast(xy_flat[t, 0].tolist(), xy_flat[t, 1].tolist()) for t in res_split["tris"])
    assert q_tris == pytest.approx(math.sqrt(0.5), rel=1e-12)


def test_balance_sweep_seeds_step_one_vs_two():
    # Cell 0 has a 3-segment rail [0, 1, 2] opposite a 1-segment rail [3].
    # With base_ndiv = [1, 1, 1, 2] and step=1, rail [3] lifts by +1 to 3 (not +2 to 4).
    base_ndiv = np.array([1, 1, 1, 2], dtype=np.int32)
    edge_len = np.array([0.008, 0.024, 0.008, 0.040], dtype=np.float64)
    cell_ids = np.array([0], dtype=np.int32)
    cell_vols = np.array([0.001], dtype=np.float64)
    cell_rails = [[[0, 1, 2], [3]]]
    cell_rail_pairs = [[]]
    cell_sides = [[]]
    cell_nlmin = np.array([2], dtype=np.int32)

    res1 = cad.balance_sweep_seeds(
        4,
        base_ndiv,
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
        80,
        600,
        1,
    )
    assert list(res1["dropped_cells"]) == []
    assert list(res1["ndiv"]) == [1, 1, 1, 3]

    res2 = cad.balance_sweep_seeds(
        4,
        base_ndiv,
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
        80,
        600,
        2,
    )
    # With step=2, an odd 3-segment rail (sum=3) vs even 1-segment rail (2) cannot parity-match -> dropped.
    assert list(res2["dropped_cells"]) == [0]

    # With even base_ndiv, step=2 converges cleanly to 6 layers.
    res2_even = cad.balance_sweep_seeds(
        4,
        np.array([2, 2, 2, 2], dtype=np.int32),
        edge_len,
        cell_ids,
        cell_vols,
        cell_rails,
        cell_rail_pairs,
        cell_sides,
        cell_nlmin,
        80,
        600,
        2,
    )
    assert list(res2_even["dropped_cells"]) == []
    assert list(res2_even["ndiv"]) == [2, 2, 2, 6]
