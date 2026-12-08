"""PlateState: one plate's cells under stable ids with face adjacency, checked splits, kernel-like numbering.

Synthetic: a row of three unit boxes glued into one conformal compound (fuse_conformal)."""

import pytest

from adacpp import cad

if not hasattr(cad, "PlateState"):
    pytest.skip("extension built without PlateState", allow_module_level=True)


def _row(n=3):
    bodies = []
    for i in range(n):
        b = cad.make_box(1.0, 1.0, 1.0)
        b = cad.transform(b, [1.0, 0.0, 0.0, i + 0.5, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.5])
        bodies.append(cad.serialize(b))
    return cad.fuse_conformal(bodies).brep


def _state():
    ps = cad.PlateState.from_brep(_row())
    # ids in BREP order; sort the cells by x so the test does not depend on that order
    by_x = sorted(ps.ids(), key=lambda i: ps.centroid(i)[0])
    return ps, by_x


def test_cells_and_face_neighbours():
    ps, (a, b, c) = _state()
    assert len(ps) == 3 and ps.ids() == [1, 2, 3]
    assert ps.face_neighbours(b) == sorted([a, c])
    assert ps.face_neighbours(a) == [b]
    assert ps.face_count() == 16  # 3 x 6 faces, 2 shared
    assert all(cad.shell_closed(ps.shape(i)) for i in ps.ids()) and ps.closed_check
    assert sum(ps.volume(i) for i in ps.ids()) == pytest.approx(3.0)


def test_split_plane_imprints_the_neighbours_and_keeps_the_volume():
    ps, (a, b, c) = _state()
    r = ps.split_plane(b, [1.5, 0.5, 0.5], [0.0, 1.0, 0.0], 1e-3, 0.0, 1, 5e-5)
    assert r.status == "ok" and len(r.pieces) == 2 and r.sections == 1 and not r.lost
    assert r.section_point == pytest.approx([1.5, 0.5, 0.5])
    # the neighbours took the imprint (one face each became two) and kept their ids
    assert ps.has(a) and ps.has(c)
    assert len(cad.faces(ps.shape(a))) == 7 and len(cad.faces(ps.shape(c))) == 7
    for p in r.pieces:
        assert sorted(ps.face_neighbours(p)) == sorted([a, c, *(q for q in r.pieces if q != p)])
    assert sum(ps.volume(i) for i in ps.ids()) == pytest.approx(3.0, rel=1e-12)
    assert ps.face_count() == 16 + 4 + 1  # four faces of the cell split (two shared ones), the section once


def test_numbering_follows_the_highest_id_left():
    ps, (_a, _b, _c) = _state()
    top = max(ps.ids())
    r = ps.split_plane(top, list(ps.centroid(top)), [0.0, 0.0, 1.0], 0.0, 0.0, 1, 5e-5)
    assert r.pieces == [top, top + 1]  # the highest id is handed on to the first piece
    mid = min(ps.ids())
    r2 = ps.split_plane(mid, list(ps.centroid(mid)), [0.0, 1.0, 0.0], 0.0, 0.0, 1, 5e-5)
    assert r2.pieces == [top + 2, top + 3]


def test_refused_and_missing_sections():
    ps, (_a, b, _c) = _state()
    before = [(i, ps.volume(i), len(cad.faces(ps.shape(i)))) for i in ps.ids()]
    # a plane that misses the cell: no section
    assert ps.split_plane(b, [1.5, 5.0, 0.5], [0.0, 1.0, 0.0]).status == "nosec"
    # a sliver piece under min_rel: refused, nothing changes
    r = ps.split_plane(b, [1.5, 0.9999, 0.5], [0.0, 1.0, 0.0], 1e-3, 0.0, 1, 5e-5)
    assert r.status == "refused" and "smallest piece" in r.why
    # (exact_trial: the trial runs non-destructively, so a refusal leaves the cells untouched)
    assert [(i, ps.volume(i), len(cad.faces(ps.shape(i)))) for i in ps.ids()] == before


def test_general_fuse_replace_and_tolerance_snapshot():
    ps, (_a, b, _c) = _state()
    tool = cad.make_box(0.2, 0.2, 3.0)  # a post through the middle cell
    tool = cad.transform(tool, [1.0, 0.0, 0.0, 1.5, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.5])
    snap = cad.ToleranceSnapshot([ps.shape(b)])
    shapes, images = cad.general_fuse([ps.shape(b), tool], 0.0)
    snap.restore()
    assert len(images[0]) == 2  # the cell: the post's part inside it and the rest
    shared = set(images[0]) & set(images[1])
    assert len(shared) == 1 and cad.volume(shapes[next(iter(shared))]) == pytest.approx(0.04)
    got = ps.replace([b], [[shapes[k] for k in images[0]]])
    assert len(got[0]) == 2 and sum(ps.volume(i) for i in ps.ids()) == pytest.approx(3.0)
    assert cad.fuse_unify(ps.shape(got[0][0]), ps.shape(got[0][1])) is not None
    (cp,) = cad.copy_shapes([ps.shape(got[0][0])])
    assert cad.volume(cp) == pytest.approx(ps.volume(got[0][0]))


def test_tighten_tolerance_after_a_fuzzy_fuse():
    """A fuzzy general fuse leaves tolerances of the size of its fuzzy value on the pieces; tighten_tolerance
    recomputes them from the geometry: a valid copy, the same volume, tolerances far below the fuzzy value."""
    a = cad.make_box(1.0, 1.0, 1.0)
    b = cad.transform(cad.make_box(1.0, 1.0, 1.0), [1.0, 0.0, 0.0, 1.0 + 2e-4, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    assert cad.max_tolerance(a) < 1e-6
    shapes, images = cad.general_fuse([a, b], 1e-3)  # the 0.2 mm gap is inside the fuzzy value: one shared face
    piece = shapes[images[0][0]]
    loose = cad.max_tolerance(piece)
    assert loose > 5e-5
    tight, valid = cad.tighten_tolerance(piece, 1e-7)
    assert valid and cad.shell_closed(tight)
    assert cad.volume(tight) == pytest.approx(cad.volume(piece))
    assert cad.max_tolerance(tight) < loose
    assert cad.max_tolerance(piece) == pytest.approx(loose)  # the original is left as it was
