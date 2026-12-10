"""Unit tests for Phase 2 CAD and hex-sweep acceleration kernels on ``adacpp.cad``:

- ``extract_cell_topology``
- ``classify_points_batch``
- ``balance_sweep_seeds``
- ``vt_on_segment_batch``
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
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [-0.5, 0.5, -0.5]], dtype=np.float64),
        np.array([[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        np.array([[0.0, 0.0, 2.5], [2.0, 0.0, 2.5], [0.0, 0.0, -1.0], [1.0, 1.0, 1.0]], dtype=np.float64),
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
        n_edges, base_ndiv, edge_len, cell_ids, cell_vols, cell_rails, cell_rail_pairs, cell_sides, cell_nlmin
    )
    ref = _reference_balance_sweep_seeds(
        n_edges, base_ndiv, edge_len, cell_ids, cell_vols, cell_rails, cell_rail_pairs, cell_sides, cell_nlmin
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
    cell_vols = [100.0, 1.0]  # cell 0 is much larger, still dropped immediately in pre-pass
    cell_rails = [[[2], [3]], [[2], [3]]]
    cell_rail_pairs = [[], []]
    cell_sides = [
        [(55, [0], [0, 1])],
        [(66, [1], [3])],
    ]
    cell_nlmin = [4, 4]

    got = cad.balance_sweep_seeds(
        n_edges, base_ndiv, edge_len, cell_ids, cell_vols, cell_rails, cell_rail_pairs, cell_sides, cell_nlmin
    )
    ref = _reference_balance_sweep_seeds(
        n_edges, base_ndiv, edge_len, cell_ids, cell_vols, cell_rails, cell_rail_pairs, cell_sides, cell_nlmin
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
        n_edges, base_ndiv, edge_len, cell_ids, cell_vols, cell_rails, cell_rail_pairs, cell_sides, cell_nlmin
    )
    ref = _reference_balance_sweep_seeds(
        n_edges, base_ndiv, edge_len, cell_ids, cell_vols, cell_rails, cell_rail_pairs, cell_sides, cell_nlmin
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
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 0.0, 0.0], [2.0, 1e-5, 0.0], [7.0, 1.0, 0.0]],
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
