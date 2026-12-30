"""imprint_planar_faces with beam axes that run along plate edges.

A curve segment lying exactly on outline edges, corner to corner, is not fused as an edge of its own:
it is reported as the edges those outline edges became. That must be the same answer as fusing it
(``reuse_outline_edges=False``, the reference), only without the fuse's most expensive case -- which
is what the last test pins, as ratios of timings rather than as seconds.

Results are compared without the kernel's numbering (``canonical`` in imprint_grid.py): vertex,
edge and face order is not part of any contract and does change with the arguments of the fuse.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import time

import pytest

cad = pytest.importorskip("adacpp.cad")

# By path, like the other helper modules under tests/: the package test runs `pytest tests/py` on a
# copy of tests/ alone, with no package around it to import from.
_spec = importlib.util.spec_from_file_location("imprint_grid", pathlib.Path(__file__).parent / "imprint_grid.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def _sq(x0, y0, x1, y1, z=0.0):
    return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]


DECK = _sq(0, 0, 10, 10)
ROW = [_sq(0, 0, 2, 2), _sq(2, 0, 4, 2), _sq(4, 0, 6, 2)]
WEB = [(2, 0, 0), (2, 2, 0), (2, 2, 3), (2, 0, 3)]

CASES = {
    "one_outline_axis_on_its_edge": ([DECK], [[(0, 0, 0), (10, 0, 0)]]),
    "reversed_axis": ([DECK], [[(10, 0, 0), (0, 0, 0)]]),
    "axis_over_three_plate_edges": (ROW, [[(0, 0, 0), (6, 0, 0)], [(6, 2, 0), (0, 2, 0)]]),
    "axis_on_part_of_an_edge": ([DECK], [[(2, 0, 0), (7, 0, 0)]]),
    "axis_past_the_edge_end": ([DECK], [[(0, 0, 0), (12, 0, 0)]]),
    "big_plate_beside_small_ones": (
        [_sq(0, 0, 6, 6), _sq(0, -2, 2, 0), _sq(2, -2, 4, 0), _sq(4, -2, 6, 0)],
        [[(0, 0, 0), (6, 0, 0)], [(0, 0, 0), (4, 0, 0)], [(2, 0, 0), (6, 0, 0)]],
    ),
    "seam_axis_crossed_by_other_axes": (
        ROW[:2],
        [[(2, 0, 0), (2, 2, 0)], [(2, 1, -1), (2, 1, 1)], [(1, -1, 0), (1, 3, 0)]],
    ),
    "polyline_on_an_edge_then_across": ([DECK], [[(0, 0, 0), (10, 0, 0), (10, 10, 0), (5, 5, 0)]]),
    "web_on_a_seam": (
        ROW[:2] + [WEB],
        [[(2, 0, 0), (2, 2, 0)], [(2, 0, 3), (2, 2, 3)], [(2, 0, 0), (2, 0, 3)]],
    ),
    "duplicate_axes": (ROW[:2], [[(2, 0, 0), (2, 2, 0)], [(2, 2, 0), (2, 0, 0)], [(2, 0, 0), (2, 2, 0)]]),
    "axis_off_the_faces": ([DECK], [[(0, 0, 9), (10, 0, 9)], [(0, 0, 0), (0, 10, 0)]]),
    "interior_axes": ([DECK], [[(5, 0, 0), (5, 10, 0)], [(0, 5, 0), (10, 5, 0)], [(0, 0, 0), (10, 0, 0)]]),
    "axis_ending_near_a_corner": ([DECK], [[(1e-7, 0, 0), (10, 0, 0)]]),
    "overlapping_plates": (
        [_sq(0, 0, 4, 4), _sq(2, 0, 6, 4)],
        [[(0, 0, 0), (4, 0, 0)], [(2, 0, 0), (6, 0, 0)], [(0, 0, 0), (6, 0, 0)]],
    ),
    "grid": bench.grid(7, 5, levels=2),
}


@pytest.mark.parametrize("name", CASES)
def test_reusing_outline_edges_is_the_same_imprint_as_fusing_every_axis(name):
    outlines, curves = CASES[name]
    got = bench.canonical(cad.imprint_planar_faces(outlines, curves, 1e-6))
    want = bench.canonical(cad.imprint_planar_faces(outlines, curves, 1e-6, reuse_outline_edges=False))
    for part in want:
        assert got[part] == want[part], part


def test_an_axis_along_several_plate_edges_is_those_edges():
    res = cad.imprint_planar_faces(ROW, [[(0, 0, 0), (6, 0, 0)]])
    assert len(res.faces) == 3
    assert len(res.curve_sources[0]) == 3
    spans = sorted(
        tuple(sorted((res.vertices[res.edges[i].start][0], res.vertices[res.edges[i].end][0])))
        for i in res.curve_sources[0]
    )
    assert spans == [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]
    assert list(res.free_edges) == []


def test_an_axis_on_a_seam_is_the_one_edge_both_plates_share():
    res = cad.imprint_planar_faces(ROW[:2], [[(2, 0, 0), (2, 2, 0)]])
    (edge,) = res.curve_sources[0]
    users = [k for k, f in enumerate(res.faces) if any(i == edge for loop in f.loops for i, _ in loop)]
    assert len(users) == 2


def test_the_grid_has_one_edge_per_axis_and_no_extra_topology():
    nx, ny, levels = 6, 4, 3
    outlines, curves = bench.grid(nx, ny, levels=levels)
    res = cad.imprint_planar_faces(outlines, curves)
    assert len(res.vertices) == levels * (nx + 1) * (ny + 1)
    assert len(res.edges) == levels * (nx * (ny + 1) + ny * (nx + 1))
    assert len(res.faces) == levels * nx * ny
    assert all(len(s) == 1 for s in res.sources)
    assert all(len(s) == 1 for s in res.curve_sources)
    assert list(res.free_edges) == []


def test_sources_of_split_merged_and_untouched_plates():
    outlines = [
        _sq(0, 0, 4, 4),  # split by the web below
        [(2, 0, 0), (2, 4, 0), (2, 4, 3), (2, 0, 3)],
        _sq(10, 0, 12, 2),  # three times the same plate, once reversed
        _sq(10, 0, 12, 2)[::-1],
        _sq(10, 0, 12, 2),
        _sq(20, 0, 24, 4),  # partly on top of each other
        _sq(22, 0, 26, 4),
        _sq(30, 0, 32, 2),  # alone
    ]
    res = cad.imprint_planar_faces(outlines)
    sources = [set(s) for s in res.sources]
    assert [len(s) for s in res.sources] == [2, 1, 1, 1, 1, 2, 2, 1]
    assert sources[2] == sources[3] == sources[4]
    assert len(sources[5] & sources[6]) == 1
    assert set().union(*sources) == set(range(len(res.faces)))
    assert len(res.faces) == 8


ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(), reason="reads the sources; a packaged test run has none")
@pytest.mark.parametrize("name", ["imprint_planar_faces_impl", "non_manifold_merge_impl"])
def test_the_fuse_of_many_plates_fills_no_history(name):
    """OCCT's history looks through all contacts once for each edge and face. That is quadratic, but only about 1 ns a
    step: it takes 14,400 plates to be half of the time, so no timing of a few seconds tells it from noise."""
    head = re.compile(rf"^\w[^\n;]*\b{name}\(", re.MULTILINE)
    bodies = []
    for path in sorted((ROOT / "src").rglob("*")):
        if path.suffix in {".h", ".cpp"}:
            text = path.read_text(encoding="utf-8")
            bodies += [text[m.start() : text.index("\n}\n", m.start())] for m in head.finditer(text)]
    (body,) = bodies
    before, performed, _ = body.partition(".Perform();")
    assert performed
    assert ".SetToFillHistory(false);" in before


def _best_of(n, outlines, curves, **kw):
    best = float("inf")
    for _ in range(n):
        t0 = time.perf_counter()
        cad.imprint_planar_faces(outlines, curves, 1e-6, **kw)
        best = min(best, time.perf_counter() - t0)
    return best


@pytest.mark.scaling
def test_axes_on_plate_edges_cost_little_more_than_the_plates_alone():
    """Ratios of best-of-three timings, never seconds, so a slow or busy machine does not fail it.

    Fusing every axis took 2.5x the plates alone at 1,600 plates and 4.6x at 14,400, growing with
    the model; reusing the outline edges it is 1.0x at every size. The bounds leave room for noise:
    1.6x for the axes, and 10x for four times the plates (6x measured, the fuse's own growth)."""
    small, large = bench.grid(10, 10), bench.grid(20, 20)
    plates_only = _best_of(3, large[0], [])
    with_axes = _best_of(3, *large)
    with_axes_small = _best_of(3, *small)
    print(
        f"\n1,600 plates: {plates_only:.3f} s alone, {with_axes:.3f} s with axes "
        f"({with_axes / plates_only:.2f}x); 400 plates with axes {with_axes_small:.3f} s "
        f"({with_axes / with_axes_small:.1f}x for 4x the plates)"
    )
    assert with_axes < 1.6 * plates_only
    assert with_axes < 10 * with_axes_small
