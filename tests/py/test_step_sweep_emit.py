"""A profile swept along a path, written to STEP by stream_ngeom_to_step and read back by OCC.

Any section but a disk used to be skipped, with nothing in drop_reasons. It is now a closed B-rep: exact
along an arc, ruled between cubics through the stations along another smooth path, and ruled from station
to station where the path has no smooth form.
"""

import math
import re
import struct

import numpy as np
import pytest
from ngeom_blob import BOOLEAN_RESULT, EXTRUDED_SOLID, Ngeom

cad = pytest.importorskip("adacpp.cad")

BAR = np.array([(-0.01, -0.1), (0.01, -0.1), (0.01, 0.1), (-0.01, 0.1)])
TEE = np.array(
    [
        (-0.005, -0.1),
        (0.005, -0.1),
        (0.005, 0.08),
        (0.05, 0.08),
        (0.05, 0.1),
        (-0.05, 0.1),
        (-0.05, 0.08),
        (-0.005, 0.08),
    ]
)
AREA = {"bar": 0.02 * 0.2, "tee": 0.01 * 0.18 + 0.1 * 0.02}
SECTION = {"bar": BAR, "tee": TEE}
UP = np.array([0.0, 0.0, 1.0])


def frames(points, tangents):
    """The section's x across the path and its y held to UP."""
    t = tangents / np.linalg.norm(tangents, axis=1)[:, None]
    x = np.cross(t, UP)
    x /= np.linalg.norm(x, axis=1)[:, None]
    return points, x, np.cross(x, t)


def arc(n, radius=2.0, angle=1.2):
    a = np.linspace(0.0, angle, n)
    p = np.c_[radius * np.cos(a), radius * np.sin(a), 0 * a]
    return frames(p, np.c_[-np.sin(a), np.cos(a), 0 * a])


def wave(n):
    t = np.linspace(0.0, 1.0, n)
    p = np.c_[3 * t, np.sin(2 * t), 0.4 * t * t]
    return frames(p, np.c_[0 * t + 3, 2 * np.cos(2 * t), 0.8 * t])


def sections(stations, outline):
    """Every station's section corners, in 3D."""
    o, x, y = stations
    return o[:, None] + x[:, None] * outline[None, :, :1] + y[:, None] * outline[None, :, 1:]


def sweep_blob(stations, outline):
    g = Ngeom()
    return g.blob(g.sweep(g.profile([g.poly_bound([tuple(p) for p in outline])]), *stations))


def extrusion(g, depth=1.0, outline=BAR):
    profile = g.profile([g.poly_bound([tuple(p) for p in outline])])
    return g.add(EXTRUDED_SOLID, struct.pack("<ii4d", profile, g.placement3(), 0.0, 0.0, 1.0, depth))


def write(tmp_path, records, **kw):
    out = tmp_path / "out.stp"
    stats = cad.stream_ngeom_to_step(records, str(out), **kw)
    return stats, out.read_bytes()


def read_solids(data):
    return [s for shape in cad.read_step_shapes(data) for s in cad.solids(shape.shape)]


def assert_closed(solid):
    assert cad.is_valid(solid)
    assert sum(len(cad.edges(f)) for f in cad.faces(solid)) == 2 * len(cad.edges(solid))
    assert cad.volume(solid) > 0


def assert_has_corners(solid, corners, tol=1e-6):
    v = np.array(cad.vertex_points(solid))
    assert np.linalg.norm(corners.reshape(-1, 3)[:, None] - v[None], axis=2).min(axis=1).max() < tol


def one_solid(tmp_path, stations, outline):
    stats, data = write(tmp_path, [("sweep", sweep_blob(stations, outline))])
    assert (stats["solids_out"], stats["solids_skipped"], stats["drop_reasons"]) == (1, 0, {})
    (solid,) = read_solids(data)
    assert_closed(solid)
    return solid, stats, data


@pytest.mark.parametrize("section", ["bar", "tee"])
def test_arc_is_exact(section, tmp_path):
    stations = arc(24)
    solid, stats, data = one_solid(tmp_path, stations, SECTION[section])
    assert stats["sweeps_faceted"] == 0
    assert b"CYLINDRICAL_SURFACE" in data and b"B_SPLINE" not in data
    assert len(cad.faces(solid)) == len(SECTION[section]) + 2
    # the section is symmetric about the path's radius: area x arc length
    assert cad.volume(solid) == pytest.approx(AREA[section] * 2.0 * 1.2, rel=1e-8)
    assert len(cad.vertex_points(solid)) == 2 * len(SECTION[section])
    assert_has_corners(solid, sections(stations, SECTION[section])[[0, -1]])


@pytest.mark.parametrize("section", ["bar", "tee"])
def test_spline_out_of_plane(section, tmp_path):
    stations = wave(24)
    solid, stats, _ = one_solid(tmp_path, stations, SECTION[section])
    assert stats["sweeps_faceted"] == 0
    assert len(cad.faces(solid)) == len(SECTION[section]) + 2
    fine = cad.loft_profiles([[tuple(p) for p in ring] for ring in sections(wave(400), SECTION[section])])
    assert cad.volume(solid) == pytest.approx(abs(cad.volume(fine)), rel=2e-5)
    assert len(cad.vertex_points(solid)) == 2 * len(SECTION[section])
    assert_has_corners(solid, sections(stations, SECTION[section])[[0, -1]])


def test_closed_path_has_no_ends(tmp_path):
    solid, _, _ = one_solid(tmp_path, arc(49, angle=2 * math.pi), TEE)
    assert cad.volume(solid) == pytest.approx(AREA["tee"] * 4 * math.pi, rel=1e-8)
    assert len(cad.faces(solid)) == 2 * len(TEE)


@pytest.mark.parametrize("sag", [0.0, 1e-7, 1e-4])
def test_nearly_straight_path(sag, tmp_path):
    t = np.linspace(0.0, 1.0, 24)
    stations = frames(np.c_[4 * t, 4 * sag * t * (1 - t), 0 * t], np.c_[0 * t + 4, 4 * sag * (1 - 2 * t), 0 * t])
    solid, _, _ = one_solid(tmp_path, stations, TEE)
    assert cad.volume(solid) == pytest.approx(AREA["tee"] * 4.0, rel=1e-6)
    assert len(cad.faces(solid)) == len(TEE) + 2
    assert_has_corners(solid, sections(stations, TEE)[[0, -1]])


def test_a_path_with_no_smooth_form_is_lofted_and_counted(tmp_path):
    o = np.c_[np.linspace(0, 2, 9), np.zeros((9, 2))]
    a = np.radians(25) * np.arange(9)  # the section turns 25 degrees from one station to the next
    x = np.c_[0 * a, np.cos(a), np.sin(a)]
    solid, stats, _ = one_solid(tmp_path, (o, x, np.cross([1.0, 0, 0], x)), BAR)
    assert stats["sweeps_faceted"] == 1
    assert_has_corners(solid, sections((o, x, np.cross([1.0, 0, 0], x)), BAR))


def test_colour_placements_path_and_units(tmp_path):
    # column-major: a quarter turn about z and a move, and a stretch along z
    turned = [0.0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1]
    stretched = [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1]
    paths = [[(1, "frame"), (10, "a")], [(1, "frame"), (11, "b")]]
    stations = arc(24)
    record = ("sweep", sweep_blob(stations, TEE), (1.0, 0.0, 0.0, 1.0), [turned, stretched], paths)
    stats, data = write(tmp_path, [record], unit_scale=0.001)
    assert (stats["solids_out"], stats["instances_out"]) == (1, 2)
    assert data.count(b"STYLED_ITEM(") == 2 and data.count(b"COLOUR_RGB('',1.,0.,0.)") == 2
    assert data.count(b"PRODUCT('frame'") == 1 and data.count(b"NEXT_ASSEMBLY_USAGE_OCCURRENCE(") == 2
    assert b"SI_UNIT(.MILLI.,.METRE.)" in data
    solids = [s for shape in cad.read_step_shapes(data, unit="MM") for s in cad.solids(shape.shape)]
    assert len(solids) == 2
    ends = sections(stations, TEE)[[0, -1]]
    for solid, m, scale in zip(solids, (turned, stretched), (1.0, 2.0)):
        assert_closed(solid)
        m = np.array(m).reshape(4, 4).T
        assert_has_corners(solid, ends @ m[:3, :3].T + m[:3, 3])
        assert cad.volume(solid) == pytest.approx(scale * AREA["tee"] * 2.4, rel=1e-6)


def bad_records():
    o, x, y = arc(24)
    nan = o.copy()
    nan[3, 0] = math.nan
    g = Ngeom()  # the first operand can be written, the second can't
    line = extrusion(g, outline=BAR[:2])
    boolean = g.blob(g.add(BOOLEAN_RESULT, struct.pack("<iii", 0, extrusion(g), line)))
    g = Ngeom()
    return {
        "sweep:zero-length-path": sweep_blob((np.ones_like(o), x, y), BAR),
        "sweep:too-few-stations": sweep_blob((o[:1], x[:1], y[:1]), BAR),
        "sweep:zero-volume": sweep_blob((o, x, x), BAR),
        "sweep:non-finite": sweep_blob((nan, x, y), BAR),
        "sweep:degenerate-profile": sweep_blob((o, x, y), np.array([(0, 0), (1, 0), (2, 0)])),
        "extrusion:degenerate-profile": g.blob(extrusion(g, outline=BAR[:2])),
        "boolean:operand-not-written": boolean,
    }


@pytest.mark.parametrize("reason", list(bad_records()))
def test_a_skipped_solid_has_a_reason_and_leaves_nothing_behind(reason, tmp_path):
    g = Ngeom()
    box = g.blob(extrusion(g))
    _, without = write(tmp_path, [("a", box), ("b", box)])
    stats, data = write(tmp_path, [("a", box), ("bad", bad_records()[reason]), ("b", box)])
    assert stats["solids_skipped"] == 1
    assert stats["drop_reasons"] == {reason: 1}
    assert data == without
    ids = re.findall(rb"^#(\d+)=", data, re.MULTILINE)
    assert len(ids) == len(set(ids))
