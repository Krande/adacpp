"""sweep_cut / fuse_conformal: conformal general fuse of solid bodies with cut tools given as data.

Synthetic joints only: a deck slab with a web standing on it, boxes made with make_box (centred on
the origin) and moved with transform."""

import pytest

from adacpp import cad

if not hasattr(cad, "sweep_cut"):
    pytest.skip("extension built without sweep_cut", allow_module_level=True)


def _box(dx, dy, dz, x=0.0, y=0.0, z=0.0):
    b = cad.make_box(dx, dy, dz)
    if x or y or z:
        b = cad.transform(b, [1.0, 0.0, 0.0, float(x), 0.0, 1.0, 0.0, float(y), 0.0, 0.0, 1.0, float(z)])
    return cad.serialize(b)


def _deck_and_web():
    deck = _box(1.0, 0.6, 0.02, z=-0.01)  # z -0.02..0
    web = _box(0.6, 0.012, 0.2, z=0.1)  # z 0..0.2, x -0.3..0.3, y -0.006..0.006
    return deck, web


def test_single_body_split_by_one_tool():
    deck, _ = _deck_and_web()
    # a vertical cut through the deck along x = 0.1
    r = cad.sweep_cut([deck], [[0.1, -1, -0.02, 0.1, 1, -0.02, 0, 0, 0.02]], [])
    assert len(r.owners) == 2 and all(o == [0] for o in r.owners)
    assert sum(r.cell_volume) == pytest.approx(r.body_volume_in[0], rel=1e-6)
    assert r.body_volume_out[0] == pytest.approx(r.body_volume_in[0], rel=1e-6)
    assert r.result_valid and r.tools_built == 1 and r.tools_failed == 0


def test_bodies_fuse_conformally_and_keep_their_volume():
    deck, web = _deck_and_web()
    r = cad.fuse_conformal([deck, web])
    assert sorted(map(tuple, r.owners)) == [(0,), (1,)]
    for a, b in zip(r.body_volume_in, r.body_volume_out):
        assert b == pytest.approx(a, rel=1e-6)
    assert r.result_valid


def test_web_footprint_cuts_the_deck_into_a_column_and_a_rest():
    deck, web = _deck_and_web()
    # the web's footprint on the deck (its two long sides), swept through the deck's thickness
    lines = [[-0.3, y, -0.02, 0.3, y, -0.02, 0, 0, 0.02] for y in (-0.006, 0.006)]
    lines += [[x, -0.006, -0.02, x, 0.006, -0.02, 0, 0, 0.02] for x in (-0.3, 0.3)]
    r = cad.sweep_cut([deck, web], lines, [])
    deck_cells = [v for v, o in zip(r.cell_volume, r.owners) if o == [0]]
    assert len(deck_cells) == 2  # the column under the web, and the rest
    assert min(deck_cells) == pytest.approx(0.6 * 0.012 * 0.02, rel=1e-6)
    for a, b in zip(r.body_volume_in, r.body_volume_out):
        assert b == pytest.approx(a, rel=1e-6)


@pytest.mark.parametrize("per_cell", [False, True])
def test_footprint_cut_both_modes_agree(per_cell):
    deck, web = _deck_and_web()
    lines = [[-0.3, y, -0.02, 0.3, y, -0.02, 0, 0, 0.02] for y in (-0.006, 0.006)]
    lines += [[x, -0.006, -0.02, x, 0.006, -0.02, 0, 0, 0.02] for x in (-0.3, 0.3)]
    r = cad.sweep_cut([deck, web], lines, [], per_cell=per_cell)
    assert len([o for o in r.owners if o == [0]]) == 2
    assert not r.uncut_cells
    for a, b in zip(r.body_volume_in, r.body_volume_out):
        assert b == pytest.approx(a, rel=1e-6)
    assert r.result_valid


def test_arc_tool():
    deck, _ = _deck_and_web()
    # a quarter arc from (0.2, 0) through its middle to (0, 0.2), centred on the origin
    m = 0.2 * 2**-0.5
    r = cad.sweep_cut([deck], [], [[0.2, 0, -0.02, m, m, -0.02, 0, 0.2, -0.02, 0, 0, 0.02]])
    assert r.tools_built == 1
    assert r.body_volume_out[0] == pytest.approx(r.body_volume_in[0], rel=1e-6)


def test_thin_overlap_goes_to_the_larger_body():
    deck = _box(1.0, 0.6, 0.02, z=-0.01)  # z -0.02..0
    # a web reaching 0.4 mm into the deck
    web = _box(0.6, 0.012, 0.2, z=0.1 - 0.0004)
    r = cad.fuse_conformal([deck, web], absorb=0.002)
    assert r.overlaps_absorbed == 1
    assert all(len(o) == 1 for o in r.owners)
    assert r.body_volume_out[0] == pytest.approx(r.body_volume_in[0], rel=1e-6)  # the deck keeps the overlap
    # without absorbing, the overlap is a cell of its own owned by both
    r = cad.fuse_conformal([deck, web])
    assert any(sorted(o) == [0, 1] for o in r.owners)


def test_heal_merges_split_faces_and_keeps_volume():
    # two touching boxes united: the union carries the seam as split faces on four sides
    a = cad.make_box(0.5, 0.4, 0.02)
    b = cad.transform(cad.make_box(0.5, 0.4, 0.02), [1.0, 0, 0, 0.5, 0, 1.0, 0, 0, 0, 0, 1.0, 0])
    body = cad.serialize(cad.boolean("UNION", a, b))
    raw = cad.fuse_conformal([body])
    healed = cad.fuse_conformal([body], heal=1e-6)
    assert len(healed.heal_report) == 1
    note = healed.heal_report[0]
    assert "faces 10->6" in note, note
    assert healed.body_volume_in[0] == pytest.approx(raw.body_volume_in[0], rel=1e-9)
    assert healed.body_volume_out[0] == pytest.approx(0.008, rel=1e-6)
    assert healed.result_valid


def test_heal_is_off_by_default():
    deck, web = _deck_and_web()
    assert list(cad.fuse_conformal([deck, web]).heal_report) == []


def test_fill_and_recut_gives_fresh_topology_with_the_same_volume():
    # a plate with a notch whose tip nearly closes onto the far edge (a sliver vertex 3 microns away)
    plate = cad.make_box(1.0, 0.4, 0.02)
    notch = cad.transform(cad.make_box(0.02, 0.4 - 3e-6, 0.04), [1.0, 0, 0, 0.0, 0, 1.0, 0, 3e-6 / 2, 0, 0, 1.0, 0])
    body = cad.serialize(cad.boolean("DIFFERENCE", plate, notch))
    v_in = cad.fuse_conformal([body]).body_volume_in[0]
    brep, note = cad.fill_and_recut(body)
    assert "replaced" in note, note
    assert cad.fuse_conformal([brep]).body_volume_in[0] == pytest.approx(v_in, rel=1e-6)
    # a region around the notch only
    brep2, note2 = cad.fill_and_recut(body, [-0.05, -0.25, -0.05, 0.05, 0.25, 0.05])
    assert "region" in note2 and "replaced" in note2, note2
    assert cad.fuse_conformal([brep2]).body_volume_in[0] == pytest.approx(v_in, rel=1e-6)


def test_fill_and_recut_extrude_rebuilds_a_plate_from_its_slab():
    deck, _ = _deck_and_web()  # deck: z -0.02..0
    brep, note = cad.fill_and_recut_extrude(deck, [0.0, 0.0, 1.0], -0.02, 0.0)
    assert "extrude replaced" in note, note
    assert cad.fuse_conformal([brep]).body_volume_in[0] == pytest.approx(1.0 * 0.6 * 0.02, rel=1e-6)


def test_fill_and_recut_bodies_over_one_region():
    deck, web = _deck_and_web()
    breps, notes = cad.fill_and_recut_bodies([deck, web], [-0.1, -0.1, -0.05, 0.1, 0.1, 0.05])
    assert len(breps) == 2 and all("replaced" in n for n in notes), notes
    r = cad.fuse_conformal(breps)
    assert r.body_volume_in[0] == pytest.approx(1.0 * 0.6 * 0.02, rel=1e-6)
    assert r.body_volume_in[1] == pytest.approx(0.6 * 0.012 * 0.2, rel=1e-6)


def test_cut_cell_by_edge_extrusion_splits_and_imprints_the_neighbour():
    deck, web = _deck_and_web()  # web stands on the deck (z 0..0.2), deck z -0.02..0
    # an edge on the deck's top face across it at x = 0.1, extruded down through the deck
    out, note = cad.cut_cell_by_edge_extrusion(deck, [0.1, -0.3, 0.0, 0.1, 0.3, 0.0], [0.0, 0.0, -1.0], [web])
    assert len(out) == 2, note
    assert "[0: 1->2 solids]" in note, note  # the deck in two
    assert cad.fuse_conformal([out[0]]).body_volume_in[0] == pytest.approx(1.0 * 0.6 * 0.02, rel=1e-6)
    # the web is not cut through (the tool only reaches its bottom face) but keeps its volume
    assert cad.fuse_conformal([out[1]]).body_volume_in[0] == pytest.approx(0.6 * 0.012 * 0.2, rel=1e-6)


def test_split_plates_batch_matches_single_and_runs_in_parallel():
    deck, web = _deck_and_web()
    lines = [[-0.6, y, -0.02, 0.6, y, -0.02, 0, 0, 0.02] for y in (-0.006, 0.006)]  # right across the deck
    out = cad.split_plates([deck, deck, web], [lines, [], []], [[], [], []], threads=2)
    assert [r.ok for r in out] == [True, True, True]
    assert out[0].cells == 3 and out[1].cells == 1 and out[2].cells == 1
    single = cad.sweep_cut([deck], lines, [], per_cell=True)
    assert len(single.owners) == out[0].cells
