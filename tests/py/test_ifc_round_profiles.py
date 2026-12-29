"""Circles and arcs of IFC profiles: the volume of what is extruded from them in STEP, in a mesh, in the records and
back in IFC.

They were read as polygons inscribed in the circle: 1.5 % too little volume for a round bar, at any tolerance asked
for, and in STEP a definition in which CAD kernels find no solid. Fillets of T, U and hollow sections, edge radii and
slopes were left out without a word, an arc trimmed by points became a whole circle, and a hole that is an IfcCircle
was lost with its product.

Every area is worked out here: a polygon with its corners as they are stated, and what each arc takes off or adds.
"""

import json
import math
import re
import struct

import numpy as np
import pytest
from ngeom_blob import CIRCLE, EXTRUDED_SOLID, POLY_LOOP
from test_ifc_scaled_items import closed_solids, glb_triangles
from test_ifc_scaled_items import volume as mesh_volume
from test_ifc_to_step_forms import (
    HERE,
    PLACED,
    SECTIONS,
    TURNED,
    Model,
    about,
    area,
    records,
)

from adacpp import cad

DEPTH = 2.0
QUARTER, FULL = math.pi / 2, 2 * math.pi


class Section:
    """`corners`: the area of its polygon, `arcs`: (+1 for one that bulges out of the material, -1 for one that bulges
    into it, radius, the angle it turns through); whole and half circles are areas of their own."""

    def __init__(self, make, corners, arcs, planes, cylinders):
        self.make, self.arcs, self.faces = make, arcs, {"plane": planes, "cylinder": cylinders}
        self.area = corners
        for way, r, turn in arcs:
            self.area += way * r * r * (turn / 2 if turn >= math.pi else turn / 2 - math.tan(turn / 2))

    def meshed(self, degrees):
        """The area with every arc divided into equal chords that turn by no more than `degrees`."""
        lost = 0.0
        for way, r, turn in self.arcs:
            n = max(2, math.ceil(turn / math.radians(degrees)))
            lost += way * r * r / 2 * (turn - n * math.sin(turn / n))
        return self.area - lost


def indexed(m, points, segments):
    rows = ",".join(f"({m.size(*p)})" for p in points)
    return m.add(f"IFCINDEXEDPOLYCURVE({m.add(f'IFCCARTESIANPOINTLIST2D(({rows}))')},({segments}),.F.)")


def circle(m, r, at=(0, 0), x=(1, 0)):
    axis = m.add(f"IFCAXIS2PLACEMENT2D({m.point(*at)},{m.direction(*x)})")
    return m.add(f"IFCCIRCLE({axis},{m.size(r)})")


def trimmed(m, basis, a, b, sense="T", master="PARAMETER"):
    return m.add(f"IFCTRIMMEDCURVE({basis},({a}),({b}),.{sense}.,.{master}.)")


def closed(m, curve, *holes):
    if holes:
        return m.add(f"IFCARBITRARYPROFILEDEFWITHVOIDS(.AREA.,$,{curve},({','.join(holes)}))")
    return m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,{curve})")


def composite(m, *segments):
    """Of (curve, whether it is run through as it is)."""
    made = [m.add(f"IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.{'T' if same else 'F'}.,{c})") for c, same in segments]
    return m.add(f"IFCCOMPOSITECURVE(({','.join(made)}),.F.)")


def half_disk(m, *trims, backwards=False):
    """Over the x axis, radius 0.5: an arc on a circle whose own x axis is the plane's y, and the straight side."""
    line = m.polyline([m.point(-0.5, 0), m.point(0.5, 0)])
    return closed(m, composite(m, (trimmed(m, circle(m, 0.5, x=(0, 1)), *trims), not backwards), (line, True)))


def angles(a, b):
    return f"IFCPARAMETERVALUE({a!r})", f"IFCPARAMETERVALUE({b!r})"


def derived(m, parent, x, y, scale, scale2=None):
    axes = f"{m.direction(*x)},{m.direction(*y)},{m.point(0.1, 0.2)},{scale!r}"
    more = f"NONUNIFORM({axes},{scale2!r})" if scale2 else f"({axes})"
    return m.add(f"IFCDERIVEDPROFILEDEF(.AREA.,$,{parent},{m.add('IFCCARTESIANTRANSFORMATIONOPERATOR2D' + more)},$)")


# Tapered flanges: the thickness is the one at a quarter of the width of I and T, and at half the width of U.
S = 0.1
RISE = math.tan(S)


def wedges(width, thickness, at, start, end):
    """The area of a flange between two places of its width, tapered, with its thickness at the place `at`."""
    return (end - start) * (thickness + RISE * (at - (start + end) / 2))


# T: the web's side x = 0.05 + tan(W) y and the flange's lower side y = 0.8 + tan(S) (x - 0.25) meet here.
W = 0.03
LEAN = math.tan(W)
TY = (0.8 + RISE * (0.05 - 0.25)) / (1 - RISE * LEAN)
TX = 0.05 + LEAN * TY
T_CORNERS = [(0.05 - LEAN, -1), (TX, TY), (0.5, 0.8 + RISE * 0.25), (0.5, 1)]
T_CORNERS += [(-x, y) for x, y in T_CORNERS[::-1]]

I_AREA, T_AREA, U_AREA = 1 * 2 - 0.8 * 1.6, 1 * 0.2 + 0.1 * 1.8, 1 * 2 - 0.9 * 1.6
ROUND = {
    "circle": Section(lambda m: m.profile("CIRCLE", 0.5), 0, [(1, 0.5, FULL)], 2, 2),
    "pipe": Section(lambda m: m.profile("CIRCLEHOLLOW", 0.5, 0.05), 0, [(1, 0.5, FULL), (-1, 0.45, FULL)], 2, 4),
    "rounded rectangle": Section(lambda m: m.profile("ROUNDEDRECTANGLE", 1, 2, 0.1), 2, [(1, 0.1, QUARTER)] * 4, 6, 4),
    "slot": Section(lambda m: m.profile("ROUNDEDRECTANGLE", 1, 2, 0.5), 2, [(1, 0.5, QUARTER)] * 4, 4, 4),
    "hollow rectangle": Section(
        lambda m: m.profile("RECTANGLEHOLLOW", 1, 2, 0.1, 0.1, 0.15),
        2 - 0.8 * 1.8,
        [(1, 0.15, QUARTER)] * 4 + [(-1, 0.1, QUARTER)] * 4,
        10,
        8,
    ),
    "hollow rectangle, inside sharp": Section(
        lambda m: m.profile("RECTANGLEHOLLOW", 1, 2, 0.1, more=f",$,{m.size(0.15)}"),
        2 - 0.8 * 1.8,
        [(1, 0.15, QUARTER)] * 4,
        10,
        4,
    ),
    "I": Section(
        lambda m: m.profile("ISHAPE", 1, 2, 0.2, 0.2, 0.1, more=",$,$"), I_AREA, [(-1, 0.1, QUARTER)] * 4, 14, 4
    ),
    "I with edges": Section(
        lambda m: m.profile("ISHAPE", 1, 2, 0.2, 0.2, 0.1, 0.05, more=",0."),
        I_AREA,
        [(-1, 0.1, QUARTER)] * 4 + [(1, 0.05, QUARTER)] * 4,
        14,
        8,
    ),
    "I tapered": Section(
        lambda m: m.profile("ISHAPE", 1, 2, 0.2, 0.2, 0.1, 0.05, more=f",{S!r}"),
        0.2 * 2 + 4 * wedges(1, 0.2, 0.25, 0.1, 0.5),
        [(-1, 0.1, QUARTER - S)] * 4 + [(1, 0.05, QUARTER - S)] * 4,
        14,
        8,
    ),
    "T": Section(
        lambda m: m.profile("TSHAPE", 2, 1, 0.1, 0.2, 0.1, 0.05, 0.03, more=",$,$"),
        T_AREA,
        [(-1, 0.1, QUARTER)] * 2 + [(1, 0.05, QUARTER)] * 2 + [(1, 0.03, QUARTER)] * 2,
        10,
        6,
    ),
    "T tapered": Section(
        lambda m: m.profile("TSHAPE", 2, 1, 0.1, 0.2, 0.1, 0.05, 0.01, more=f",{W!r},{S!r}"),
        area(T_CORNERS),
        [(-1, 0.1, QUARTER - S - W)] * 2 + [(1, 0.05, QUARTER - S)] * 2 + [(1, 0.01, QUARTER - W)] * 2,
        10,
        6,
    ),
    "U": Section(
        lambda m: m.profile("USHAPE", 2, 1, 0.1, 0.2, 0.1, 0.05, more=",$"),
        U_AREA,
        [(-1, 0.1, QUARTER)] * 2 + [(1, 0.05, QUARTER)] * 2,
        10,
        4,
    ),
    "U tapered": Section(
        lambda m: m.profile("USHAPE", 2, 1, 0.1, 0.2, 0.1, 0.05, more=f",{S!r}"),
        0.1 * 2 + 2 * wedges(1, 0.2, 0.5, 0.1, 1),
        [(-1, 0.1, QUARTER - S)] * 2 + [(1, 0.05, QUARTER - S)] * 2,
        10,
        4,
    ),
    "indexed curve": Section(
        lambda m: closed(m, indexed(m, [(-0.5, 0), (0.5, 0), (0, 0.5)], "IFCLINEINDEX((1,2)),IFCARCINDEX((2,3,1))")),
        0,
        [(1, 0.5, math.pi)],
        3,
        1,
    ),
    "trimmed by angles": Section(lambda m: half_disk(m, *angles(1.5 * math.pi, QUARTER)), 0, [(1, 0.5, math.pi)], 3, 1),
    "trimmed by points": Section(
        lambda m: half_disk(m, m.point(0.5, 0), m.point(-0.5, 0), "T", "CARTESIAN"), 0, [(1, 0.5, math.pi)], 3, 1
    ),
    "trimmed against the circle": Section(
        lambda m: half_disk(m, *angles(QUARTER, 1.5 * math.pi), "F", backwards=True), 0, [(1, 0.5, math.pi)], 3, 1
    ),
    "whole circle": Section(lambda m: closed(m, circle(m, 0.5, (1, 2))), 0, [(1, 0.5, FULL)], 2, 2),
    "round holes": Section(
        lambda m: closed(m, m.polyline([m.point(*p) for p in [*about(1, 2), about(1, 2)[0]]]), *drills(m)),
        2,
        [(-1, 0.1, FULL), (-1, 0.2, FULL)],
        6,
        4,
    ),
    "derived": Section(
        lambda m: derived(m, m.profile("CIRCLE", 0.25), (0.6, 0.8), (-0.8, 0.6), 2.0), 0, [(1, 0.5, FULL)], 2, 2
    ),
    "derived mirror": Section(
        lambda m: derived(m, m.profile("ISHAPE", 1, 2, 0.2, 0.2, 0.1, more=",$,$"), (-1, 0), (0, 1), 1.0),
        I_AREA,
        [(-1, 0.1, QUARTER)] * 4,
        14,
        4,
    ),
}
# a hole may run either way round
drills = lambda m: (
    circle(m, 0.1, (0, 0.5)),
    composite(m, (trimmed(m, circle(m, 0.2, (0, -0.5)), *angles(0.0, FULL)), False)),
)
every_section = pytest.mark.parametrize("name", ROUND)


def surfaces(path):
    """How many faces of each kind OCCT finds in every solid, and its volume."""
    found = []
    for s in cad.read_step_shapes(path.read_bytes()):
        assert cad.is_valid(s.shape) and len(cad.solids(s.shape)) == 1
        kinds = [cad.face_surface_type(f) for f in cad.faces(s.shape)]
        found.append(({k: kinds.count(k) for k in set(kinds)}, cad.volume(s.shape)))
    return found


def to_glb(source, tmp_path, degrees):
    out = tmp_path / "out.glb"
    cad.stream_ifc_to_glb(str(source), str(out), angular_deg=degrees, meshopt=False, num_threads=1)
    return np.asarray(glb_triangles(out), float).reshape(-1, 3, 3)


@pytest.mark.parametrize("unit", [1.0, 0.001], ids=["m", "mm"])
@every_section
def test_step(name, unit, tmp_path):
    m, section = Model(unit), ROUND[name]
    solid = m.extrusion(section.make(m), depth=DEPTH)
    m.part("here", solid)
    m.part("turned", solid, at=TURNED)
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(m.write(tmp_path / "in.ifc")), str(out))
    assert (stats["solids_out"], stats["not_brep"], stats["not_exact"], stats["drop_reasons"]) == (2, {}, {}, {})
    for kinds, volume in surfaces(out):
        assert kinds == section.faces
        assert volume == pytest.approx(section.area * DEPTH, rel=1e-6)
    assert records(out, "CYLINDRICAL_SURFACE") == 2 * section.faces["cylinder"]
    ours = list(cad.StepNgeomStream(str(out)))
    assert len(ours) == 2
    mesh = cad.stream_step_to_meshes(str(out), deflection=0.0, angular_deg=3.0)
    tris = np.array(mesh.positions, float).reshape(-1, 3)[np.array(mesh.indices, int)].reshape(-1, 3, 3)
    assert mesh_volume(tris) * unit**3 == pytest.approx(2 * section.area * DEPTH, rel=2e-3)


@every_section
def test_the_mesh_follows_the_tolerance(name, tmp_path):
    m, section = Model(), ROUND[name]
    m.part("part", m.extrusion(section.make(m), depth=DEPTH), at=PLACED)
    source = m.write(tmp_path / "in.ifc")
    for degrees in (19.0, 4.0):
        tris = to_glb(source, tmp_path, degrees)
        assert mesh_volume(tris) == pytest.approx(section.meshed(degrees) * DEPTH, rel=2e-5)
        assert closed_solids(tris) == 1
    assert mesh_volume(tris) == pytest.approx(section.area * DEPTH, rel=3e-3)


@every_section
def test_back_to_ifc(name, tmp_path):
    """By way of the records, whose profiles hold the arcs."""
    m, section = Model(), ROUND[name]
    m.part("part", m.extrusion(section.make(m), depth=DEPTH), at=PLACED)
    stream = cad.IfcNgeomStream(str(m.write(tmp_path / "in.ifc")))
    rows = [(meta.id, bytes(blob), None, meta.transforms) for blob, meta in stream]
    assert (len(rows), stream.products_skipped) == (1, 0)
    back = tmp_path / "back.ifc"
    cad.stream_ngeom_to_ifc(rows, str(back))
    text = back.read_text().upper()
    assert "IFCEXTRUDEDAREASOLID" in text
    assert "IFCARCINDEX" in text or "IFCCIRCLE" in text
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(back), str(out))
    assert (stats["not_exact"], stats["not_brep"]) == ({}, {})
    ((kinds, volume),) = surfaces(out)
    assert (kinds, volume) == (section.faces, pytest.approx(section.area * DEPTH, rel=1e-6))


@every_section
def test_against_ifcopenshell(name, tmp_path):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    geom = pytest.importorskip("ifcopenshell.geom")
    if name in ("I tapered", "T tapered"):
        pytest.skip("it takes the thickness of these flanges at another place")
    if name == "slot":
        pytest.skip("it makes nothing of a rounded rectangle whose arcs meet")
    m, section = Model(), ROUND[name]
    part = m.part("part", m.extrusion(section.make(m), depth=DEPTH))
    file = ifcopenshell.open(str(m.write(tmp_path / "in.ifc")))
    settings = geom.settings()
    settings.set("mesher-angular-deflection", math.radians(4))
    settings.set("mesher-linear-deflection", 1e-4)
    shape = geom.create_shape(settings, file.by_id(int(part[1:])))  # its geometry lives as long as it does
    tris = np.array(shape.geometry.verts).reshape(-1, 3)[np.array(shape.geometry.faces).reshape(-1, 3)]
    assert mesh_volume(tris) == pytest.approx(section.area * DEPTH, rel=3e-3)


def test_an_unequal_scale_makes_ellipses(tmp_path):
    m = Model()
    profile = derived(m, m.profile("CIRCLEHOLLOW", 0.25, 0.05), (0.6, 0.8), (-0.8, 0.6), 2.0, 3.0)
    m.part("part", m.extrusion(profile, depth=DEPTH))
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert (stats["not_brep"], stats["not_exact"]) == ({}, {})
    expected = math.pi * (0.25**2 - 0.2**2) * 2 * 3 * DEPTH
    ((_, volume),) = surfaces(out)
    assert volume == pytest.approx(expected, rel=1e-6)
    assert records(out, "ELLIPSE") == 8  # two halves of both outlines, at both ends
    assert mesh_volume(to_glb(source, tmp_path, 3.0)) == pytest.approx(expected, rel=1e-3)


# -- sizes that leave no room for each other -------------------------------------------------------------------------

LARGE, STEEP, POLYGON = "radius-too-large", "slope-too-steep", "outline-is-a-polygon"
MISFITS = {
    "rectangle": (lambda m: m.profile("ROUNDEDRECTANGLE", 1, 2, 0.7), 2 - (4 - math.pi) * 0.25, LARGE),
    "I": (
        lambda m: m.profile("ISHAPE", 1, 2, 0.2, 0.2, 0.6, more=",$,$"),
        I_AREA + (4 - math.pi) * 0.4**2,
        LARGE,
    ),
    "U, two radii on one side": (
        lambda m: m.profile("USHAPE", 2, 1, 0.1, 0.2, 0.9, 0.15, more=",$"),
        # the inner side of the flange has 0.9 for 1.05
        U_AREA + (2 - math.pi / 2) * (0.9**2 - 0.15**2) * (0.9 / 1.05) ** 2,
        LARGE,
    ),
    "I with a steep flange": (lambda m: m.profile("ISHAPE", 1, 2, 0.2, 0.2, more=",$,$,1.2"), I_AREA, STEEP),
    "T with a steep web": (lambda m: m.profile("TSHAPE", 2, 1, 0.1, 0.2, more=",$,$,$,0.2,$"), T_AREA, STEEP),
    "U with a steep flange": (lambda m: m.profile("USHAPE", 2, 1, 0.1, 0.2, more=",$,$,0.6"), U_AREA, STEEP),
}
# T: (web, flange). Both of -0.9 meet on the wrong side; that web alone would be wider at its foot than the flange.
TOO_STEEP = {
    "I": (1.2, -1.0, -1.2, 1.8, -1.8, math.pi + 0.1, 0.1 - math.pi),
    "U": (0.6, -1.0, 1.8, -1.8, math.pi + 0.1, 0.1 - math.pi),
    "T": ((0, 0.8), (0, -1.0), (0, -1.5), (0, 1.8), (0, -1.8), (0, math.pi + 0.1), (0.2, 0), (-1.5, 0), (1.8, 0))
    + ((math.pi + 0.03, 0), (-0.9, -0.9)),
}
PLAIN = {
    "I": (lambda m, k: m.profile("ISHAPE", 1, 2, 0.2, 0.2, more=f",$,$,{k!r}"), 1 * 2 - 0.8 * 1.6),
    "U": (lambda m, k: m.profile("USHAPE", 2, 1, 0.2, 0.2, more=f",$,$,{k!r}"), 1 * 2 - 0.8 * 1.6),
    "T": (
        lambda m, k: m.profile("TSHAPE", 2, 1, 0.2, 0.2, more=f",$,$,$,{float(k[0])!r},{float(k[1])!r}"),
        1 * 0.2 + 0.2 * 1.8,
    ),
}
for kind, slopes in TOO_STEEP.items():
    for k in slopes:
        make, without = PLAIN[kind]
        MISFITS[f"{kind}, slope {k}"] = (lambda m, make=make, k=k: make(m, k), without, STEEP)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("name", MISFITS)
def test_a_size_that_does_not_fit_is_counted(name, native, tmp_path, capfd):
    make, expected, why = MISFITS[name]
    counted = {f"extrusion:{why}": 1}
    if native and why == LARGE:
        counted[f"extrusion:{POLYGON}"] = 1  # two reasons, and both are told
    m = Model()
    m.part("misfit", m.extrusion(make(m), depth=DEPTH))
    m.part("good", SECTIONS["I"][0](m), at=PLACED)
    source, out = str(m.write(tmp_path / "in.ifc")), tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(source, str(out), native_solids=native)
    assert (stats["not_exact"], stats["solids_out"]) == (counted, 2)
    if not native:
        assert stats["not_brep"] == {}
        assert surfaces(out)[0][1] == pytest.approx(expected * DEPTH, rel=1e-6)
    assert f"'misfit' ({why})" in capfd.readouterr().err
    assert len(list(cad.IfcNgeomStream(source))) == 2
    assert f"'misfit' ({why})" in capfd.readouterr().err
    cad.stream_ifc_to_glb(source, str(tmp_path / "out.glb"))
    assert "1 of 2 products have a profile" in capfd.readouterr().err


def t_area(web, flange):
    """Half of it: from the web's side x = 0.1 + kw y to the flange's lower side y = 0.8 + kf (x - 0.25)."""
    kw, kf = math.tan(web), math.tan(flange)
    y = (0.8 + kf * (0.1 - 0.25)) / (1 - kf * kw)
    x = 0.1 + kw * y
    return 2 * area([(0, -1), (0.1 - kw, -1), (x, y), (0.5, 0.8 + kf * 0.25), (0.5, 1), (0, 1)])


SLOPED = {
    # the thickness 0.2 is at a quarter of the width of I and T, and at half the width of U
    "I": lambda k: 0.2 * 2 + 4 * 0.4 * (0.2 + math.tan(k) * (0.25 - 0.3)),
    "U": lambda k: 0.2 * 2 + 2 * 0.8 * (0.2 + math.tan(k) * (0.5 - 0.6)),
    "T": lambda k: t_area(*k),
}
GENTLE = [(kind, k) for kind in "IU" for k in (0.1, -0.1, 0.01, -0.3)]
GENTLE += [("T", k) for k in ((0, 0.1), (0, -0.1), (0.03, 0), (-0.03, 0), (0.03, -0.1), (-0.03, 0.1), (0, -0.4))]


@pytest.mark.parametrize("kind, k", GENTLE)
def test_a_slope_that_fits_is_kept(kind, k, tmp_path):
    m = Model()
    m.part("part", m.extrusion(PLAIN[kind][0](m, k), depth=DEPTH))
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(m.write(tmp_path / "in.ifc")), str(out))
    assert (stats["not_exact"], stats["not_brep"]) == ({}, {})
    ((kinds, volume),) = surfaces(out)
    assert kinds == {"plane": 10 if kind != "I" else 14}
    assert volume == pytest.approx(SLOPED[kind](k) * DEPTH, rel=1e-6)


# -- placements with an axis -------------------------------------------------------------------------------------------


def axis3(m, axis, x=(1, 0, 0), at=(0, 0, 0)):
    return m.add(f"IFCAXIS2PLACEMENT3D({m.point(*at)},{m.direction(*axis)},{m.direction(*x)})")


@pytest.mark.parametrize("trims", ["parameters", "points"])
@pytest.mark.parametrize("up, x", [(1, 0), (-1, 0), (-1, 0.7), (1, 0.7), (-3, 2.5)])
def test_an_arc_runs_round_the_axis_of_its_circle(up, x, trims, tmp_path):
    """The quarter of a disk from the x axis of the circle to its y axis, which is on the other side of x if the axis
    points down. The other way round it would be three quarters, or a quarter somewhere else."""
    hand = math.copysign(1, up)
    ax, ay = np.array([math.cos(x), math.sin(x)]), hand * np.array([-math.sin(x), math.cos(x)])
    m = Model()
    basis = m.add(f"IFCCIRCLE({axis3(m, (0, 0, up), (*ax, 0), (2, 3, 0))},{m.size(1)})")
    ends = [m.point(*(np.array([2, 3]) + a)) for a in (ax, ay)]
    arc = (
        trimmed(m, basis, *angles(0.0, QUARTER))
        if trims == "parameters"
        else trimmed(m, basis, *ends, "T", "CARTESIAN")
    )
    m.part(
        "part", m.extrusion(closed(m, composite(m, (arc, True), (m.polyline([ends[1], m.point(2, 3), ends[0]]), True))))
    )
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert (stats["solids_out"], stats["not_exact"], stats["drop_reasons"]) == (1, {}, {})
    ((kinds, volume),) = surfaces(out)
    depth = volume / (math.pi / 4)
    assert kinds == {"plane": 4, "cylinder": 1}
    tris = to_glb(source, tmp_path, 4.0).reshape(-1, 3)
    local = (tris[:, :2] - [2, 3]) @ np.column_stack([ax, ay])
    assert local.min() == pytest.approx(0, abs=1e-6) and local.max(axis=0) == pytest.approx([1, 1], abs=1e-6)
    assert depth == pytest.approx(np.ptp(tris[:, 2]), rel=1e-5)


@pytest.mark.parametrize("up", [1, -1])
def test_a_profile_placed_with_an_axis(up, tmp_path):
    """A T, whose flange is on the side that its y points to."""
    m = Model()
    tee = m.profile("TSHAPE", 2, 1, 0.1, 0.2, 0.1, 0.05, 0.03, more=",$,$")
    row = next(i for i, text in enumerate(m.lines) if text.startswith(f"{tee}="))
    place = axis3(m, (0, 0, up), at=(5, 0, 0))
    m.lines.append(m.lines.pop(row))
    m.lines[-1] = re.sub(r"(\.AREA\.,\$,)[^,]+,", rf"\g<1>{place},", m.lines[-1])
    m.part("part", m.extrusion(tee, depth=DEPTH))
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    cad.stream_ifc_to_step(str(source), str(out))
    assert surfaces(out) == [(ROUND["T"].faces, pytest.approx(ROUND["T"].area * DEPTH, rel=1e-6))]
    tris = to_glb(source, tmp_path, 4.0)
    assert mesh_volume(tris) == pytest.approx(ROUND["T"].meshed(4.0) * DEPTH, rel=2e-5)
    wide = tris.reshape(-1, 3)[np.abs(tris.reshape(-1, 3)[:, 0] - 5) > 0.4]
    assert np.sign(wide[:, 1]).tolist() == [up] * len(wide)


@pytest.mark.parametrize("what", ["profile", "arc", "circle"])
def test_an_axis_out_of_the_plane_is_a_loss(what, tmp_path, capfd):
    """What such a placement would make of the profile isn't guessed."""
    m = Model()
    leaning = axis3(m, (0, 1, 1))
    if what == "profile":
        profile = m.add(f"IFCCIRCLEPROFILEDEF(.AREA.,$,{leaning},{m.size(1)})")
    else:
        basis = m.add(f"IFCCIRCLE({leaning},{m.size(1)})")
        line = (m.polyline([m.point(0, 1), m.point(0, 0), m.point(1, 0)]), True)
        profile = closed(
            m, basis if what == "circle" else composite(m, (trimmed(m, basis, *angles(0.0, QUARTER)), True), line)
        )
    m.part("leaning", m.extrusion(profile, depth=DEPTH))
    m.part("good", SECTIONS["I"][0](m), at=PLACED)
    out = tmp_path / "out.stp"
    cad.stream_ifc_to_step(str(m.write(tmp_path / "in.ifc")), str(out))
    assert "leans out of its plane" in capfd.readouterr().err


# -- everything else that a profile goes through ----------------------------------------------------------------------


def test_a_cylinder_primitive(tmp_path):
    m = Model()
    m.part("part", m.add(f"IFCRIGHTCIRCULARCYLINDER(#2,{m.size(DEPTH, 0.5)})"))
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert (stats["not_brep"], stats["not_exact"]) == ({}, {})
    section = ROUND["circle"]
    assert surfaces(out) == [(section.faces, pytest.approx(section.area * DEPTH, rel=1e-6))]
    assert mesh_volume(to_glb(source, tmp_path, 4.0)) == pytest.approx(section.meshed(4.0) * DEPTH, rel=2e-5)


def beside(m, profile, angle=1.0):
    """`profile` turned about an axis 3 from its middle."""
    axis = m.add(f"IFCAXIS1PLACEMENT({m.point(3, 0, 0)},{m.direction(0, 1, 0)})")
    return m.add(f"IFCREVOLVEDAREASOLID({profile},#2,{axis},{angle!r})")


def along(m, profile, length=4):
    path = m.polyline([m.point(0, 0, 0), m.point(0, 0, length)])
    return m.add(f"IFCFIXEDREFERENCESWEPTAREASOLID({profile},#2,{path},$,$,{m.direction(1, 0, 0)})")


def cut(m, a, b):
    return m.add(f"IFCBOOLEANRESULT(.DIFFERENCE.,{a},{b})")


def test_a_native_definition_stays_one(tmp_path):
    """Its outline is a polygon where the source has an arc, and that is counted. A straight outline is not counted."""
    m = Model()
    for name in ("circle", "I with edges"):
        m.part(name, m.extrusion(ROUND[name].make(m), depth=DEPTH))
    m.part("straight", m.extrusion(m.profile("RECTANGLE", 1, 2), depth=DEPTH))
    m.part("hollow", m.extrusion(ROUND["pipe"].make(m), depth=DEPTH), at=PLACED)  # it is written as exact faces
    source, out = str(m.write(tmp_path / "in.ifc")), tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(source, str(out), native_solids=True)
    assert stats["not_brep"] == {"EXTRUDED_AREA_SOLID": 3} and records(out, "EXTRUDED_AREA_SOLID") == 3
    assert stats["not_exact"] == {f"extrusion:{POLYGON}": 2}
    assert cad.stream_ifc_to_step(source, str(out))["not_exact"] == {}


SOLIDS = {
    "revolve": beside,
    "sweep": along,
    # an operand is written as its definition
    "boolean": lambda m, p: cut(m, m.box((-3, -3, 0), (3, 3, 1)), m.extrusion(p, depth=DEPTH)),
}


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("section", ["circle", "I", "straight"])
@pytest.mark.parametrize("kind", SOLIDS)
def test_a_polygon_that_stands_for_a_curve_is_counted(kind, section, native, tmp_path):
    """In every solid that isn't written as exact faces; one whose outline is straight in the source is not counted."""
    m = Model()
    profile = m.profile("RECTANGLE", 1, 2) if section == "straight" else ROUND[section].make(m)
    m.part("part", SOLIDS[kind](m, profile))
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(m.write(tmp_path / "in.ifc")), str(out), native_solids=native)
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    assert stats["not_exact"] == ({} if section == "straight" else {f"{kind}:{POLYGON}": 1})


@pytest.mark.parametrize("scale", [(2, 2, 2), (2, 3, 1)], ids=["equal", "unequal"])
@pytest.mark.parametrize("section", ["circle", "straight"])
def test_a_polygon_is_counted_under_any_placement(section, scale, tmp_path):
    """An unequal scale makes a sweep of a revolved solid, which holds nothing but polygons. A solid is counted once,
    however often it is placed."""
    m = Model()
    source = m.map(beside(m, m.profile("RECTANGLE", 1, 2) if section == "straight" else ROUND[section].make(m)))
    m.part("part", m.mapped(source, scale), m.mapped(source, scale, (30, 0, 0)))
    stats = cad.stream_ifc_to_step(str(m.write(tmp_path / "in.ifc")), str(tmp_path / "out.stp"))
    assert (stats["solids_out"], stats["not_exact"]) == (1, {} if section == "straight" else {f"revolve:{POLYGON}": 1})


def test_a_polygon_is_counted_from_records_too(tmp_path):
    m = Model()
    m.part("bar", m.extrusion(ROUND["circle"].make(m), depth=DEPTH))
    m.part("ring", beside(m, ROUND["circle"].make(m)), at=PLACED)
    m.part("block", m.extrusion(m.profile("RECTANGLE", 1, 2), depth=DEPTH), at=TURNED)
    rows = [
        (meta.id, bytes(blob), None, meta.transforms)
        for blob, meta in cad.IfcNgeomStream(str(m.write(tmp_path / "in.ifc")))
    ]
    for native, bars in ((False, 0), (True, 1)):
        stats = cad.stream_ngeom_to_step(rows, str(tmp_path / "out.stp"), native_solids=native)
        expected = {f"revolve:{POLYGON}": 1, **({f"extrusion:{POLYGON}": 1} if bars else {})}
        assert (stats["solids_out"], stats["not_exact"]) == (3, expected)


# -- which way outlines run --------------------------------------------------------------------------------------------


def loop(m, corners, ccw):
    corners = corners if ccw else corners[::-1]
    return m.polyline([m.point(*p) for p in [*corners, corners[0]]])


def with_holes(m, outer, inner):
    """4 x 2 with two square holes of 0.6, each run through as `inner` says."""
    holes = [[(x + dx, y) for x, y in about(0.6, 0.6)] for dx in (-1, 1)]
    return closed(m, loop(m, about(4, 2), outer), *(loop(m, h, way) for h, way in zip(holes, inner)))


HOLED = 8 - 2 * 0.36
ways = pytest.mark.parametrize("inner", [(1, 1), (0, 0), (1, 0)], ids=["ccw", "cw", "one each way"])
outer_ways = pytest.mark.parametrize("outer", [1, 0], ids=["outer ccw", "outer cw"])


@ways
@outer_ways
def test_a_straight_hole_may_run_either_way(outer, inner, tmp_path):
    """One that ran against the outer outline was turned round to run with it: its walls faced into the material,
    and the volume of the mesh was too large."""
    m = Model()
    m.part("part", m.extrusion(with_holes(m, outer, inner), depth=DEPTH), at=TURNED)
    source, out, back = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp", tmp_path / "back.ifc"

    def right(path):
        tris = to_glb(path, tmp_path, 20.0)
        assert mesh_volume(tris) == pytest.approx(HOLED * DEPTH, rel=1e-5)
        assert closed_solids(tris) == 1
        for native in (False, True):  # one with holes is written as its faces either way
            stats = cad.stream_ifc_to_step(str(path), str(out), native_solids=native)
            assert (stats["not_brep"], stats["not_exact"], stats["drop_reasons"]) == ({}, {}, {})
            assert surfaces(out) == [({"plane": 14}, pytest.approx(HOLED * DEPTH, rel=1e-6))]

    right(source)
    rows = [(meta.id, bytes(blob), None, meta.transforms) for blob, meta in cad.IfcNgeomStream(str(source))]
    assert cad.stream_ngeom_to_ifc(rows, str(back))["solids_out"] == 1
    assert "IFCEXTRUDEDAREASOLID" in back.read_text().upper()
    right(back)


@ways
@outer_ways
@pytest.mark.parametrize("make, length", [(along, 4), (beside, 3)], ids=["along a path", "revolved"])
def test_a_straight_hole_of_other_solids(make, length, outer, inner, tmp_path):
    m = Model()
    m.part("part", make(m, with_holes(m, outer, inner)))
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    tris = to_glb(source, tmp_path, 2.0)
    assert abs(mesh_volume(tris)) == pytest.approx(HOLED * length, rel=2e-3)
    assert closed_solids(tris) == 1
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert (stats["solids_out"], stats["not_exact"]) == (1, {})
    if make is along:
        assert surfaces(out) == [({"plane": 14}, pytest.approx(HOLED * length, rel=1e-6))]


@outer_ways
def test_a_native_definition_of_an_outline_either_way(outer, tmp_path):
    m = Model()
    m.part("part", m.extrusion(closed(m, loop(m, about(4, 2), outer)), depth=DEPTH))
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(source), str(out), native_solids=True)
    assert (stats["not_brep"], stats["not_exact"]) == ({"EXTRUDED_AREA_SOLID": 1}, {})
    mesh = cad.stream_step_to_meshes(str(out))
    tris = np.array(mesh.positions, float).reshape(-1, 3)[np.array(mesh.indices, int)].reshape(-1, 3, 3)
    assert mesh_volume(tris) == pytest.approx(8 * DEPTH, rel=1e-5)
    assert mesh_volume(to_glb(source, tmp_path, 20.0)) == pytest.approx(8 * DEPTH, rel=1e-5)


def test_straight_profiles_are_polygons(tmp_path):
    """The record of a profile without an arc, and so all that is made of it, is as it was."""
    m = Model()
    names = [n for n in SECTIONS]
    for n in names:
        m.part(n, SECTIONS[n][0](m))
    m.part("no radius", m.extrusion(m.profile("ISHAPE", 1, 2, 0.2, 0.2, 0, 0, more=",0.")))
    for blob, _ in cad.IfcNgeomStream(str(m.write(tmp_path / "in.ifc"))):
        tags = [tag for tag, _ in payloads(bytes(blob))]
        assert POLY_LOOP in tags and CIRCLE not in tags


def payloads(blob):
    at, found = 16, []
    for _ in range(struct.unpack_from("<i", blob, 12)[0]):
        tag, size = struct.unpack_from("<ii", blob, at)
        found.append((tag, blob[at + 8 : at + 8 + size]))
        at += 8 + size
    return found


def test_the_frame_of_a_round_opening_is_square(tmp_path):
    """An opening is moved by a matrix in single precision, which would leave its circles ellipses."""
    m = Model()
    at = ((1.1, 2.2, 3.3), (0.36, 0.48, 0.8), (0.8, -0.6, 0))
    host = m.part("host", m.box((-2, -2, -2), (2, 2, 2)), at=at)
    hole = m.part("hole", m.extrusion(m.profile("CIRCLE", 0.5), depth=6), at=at)
    m.lines[-1] = m.lines[-1].replace("IFCBUILDINGELEMENTPROXY", "IFCOPENINGELEMENT")
    m.add(f"IFCRELVOIDSELEMENT('0v{m.n:020d}',$,$,$,{host},{hole})")
    source = m.write(tmp_path / "in.ifc")
    ((blob, _),) = cad.IfcNgeomStream(str(source))
    made = payloads(bytes(blob))
    assert CIRCLE in [tag for tag, _ in made]
    checked = 0
    for tag, body in made:
        if tag == EXTRUDED_SOLID:
            _, place = struct.unpack_from("<ii", body)
            f = np.array(struct.unpack("<9d", made[place][1])).reshape(3, 3)
            checked += 1
            if checked == 2 or len([t for t, _ in made if t == EXTRUDED_SOLID]) == 1:
                assert np.linalg.norm(f[1:], axis=1) == pytest.approx([1, 1], abs=1e-14)
                assert abs(f[1] @ f[2]) < 1e-14
    assert checked == 2
    # the cutter goes 2 deep into the host
    expected = 64 - 2 * ROUND["circle"].meshed(4.0)
    assert mesh_volume(to_glb(source, tmp_path, 4.0)) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("scale", [(2, 2, 2), (2, 3, 1), (-1, 1, 1)], ids=["equal", "unequal", "mirror"])
def test_a_round_opening_from_a_mapped_item(scale, tmp_path):
    m = Model()
    host = m.part("host", m.box((-2, -2, 0), (2, 2, 1)))
    bar = m.extrusion(m.profile("CIRCLE", 0.5), depth=3)
    hole = m.part("hole", m.mapped(m.map(bar), scale, (0, 0, -1)))
    m.lines[-1] = m.lines[-1].replace("IFCBUILDINGELEMENTPROXY", "IFCOPENINGELEMENT")
    m.add(f"IFCRELVOIDSELEMENT('0v{m.n:020d}',$,$,$,{host},{hole})")
    expected = 16 - math.pi * 0.25 * abs(scale[0] * scale[1])
    found = mesh_volume(to_glb(m.write(tmp_path / "in.ifc"), tmp_path, 3.0))
    assert found == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("name", ["circle", "hollow rectangle", "T tapered"])
def test_revolved(name, tmp_path):
    """Turned about an axis beside it, 3 from the middle of a section that is as wide on both sides."""
    m, section = Model(), ROUND[name]
    m.part("part", beside(m, section.make(m)))
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    assert mesh_volume(to_glb(source, tmp_path, 2.0)) == pytest.approx(section.area * 3, rel=2e-3)
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert stats["not_brep"] == {"REVOLVED_AREA_SOLID": 1}


PATHS = {"straight": [(0, 0, 0), (0, 0, 4)], "bent": [(0, 0, 0), (0, 0, 2), (0, 2, 2)]}


@pytest.mark.parametrize("bent", PATHS)
@pytest.mark.parametrize("name", ["circle", "pipe"])
def test_a_disk_along_a_path_keeps_its_circles(name, bent, tmp_path):
    """With its centre on the path it was a polygon of 21 sides, at any tolerance and in the records."""
    m, section = Model(), ROUND[name]
    path = m.polyline([m.point(*p) for p in PATHS[bent]])
    profile = section.make(m)
    m.part("part", m.add(f"IFCFIXEDREFERENCESWEPTAREASOLID({profile},#2,{path},$,$,{m.direction(1, 0, 0)})"))
    source, out, back = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp", tmp_path / "back.ifc"
    counts = []
    for degrees in (20.0, 4.0):
        tris = to_glb(source, tmp_path, degrees)
        assert closed_solids(tris) == 1
        # the section halfway round a corner isn't stretched, so both legs get thinner towards it
        length = 4 if bent == "straight" else 4 * (1 + math.sqrt(0.5)) / 2
        assert abs(mesh_volume(tris)) == pytest.approx(section.meshed(degrees) * length, rel=2e-5)
        counts.append(len(tris))
    assert counts[1] > 4 * counts[0]

    # from the file: faces in which CAD kernels find a solid, of a polygon
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert (stats["not_brep"], stats["not_exact"]) == ({}, {f"sweep:{POLYGON}": 1})
    assert len(surfaces(out)) == 1

    # from the records, which hold circles: a swept disk, and its radii
    rows = [(meta.id, bytes(blob), None, meta.transforms) for blob, meta in cad.IfcNgeomStream(str(source))]
    assert CIRCLE in [tag for tag, _ in payloads(rows[0][1])]
    stats = cad.stream_ngeom_to_step(rows, str(out))
    assert (stats["not_brep"], stats["not_exact"]) == ({"SWEPT_DISK_SOLID": 1}, {})
    radii = "0.5,$" if name == "circle" else "0.5,0.45"
    assert re.search(rf"SWEPT_DISK_SOLID\('[^']*',#\d+,{re.escape(radii)},", out.read_text())
    cad.stream_ngeom_to_ifc(rows, str(back))
    assert re.search(rf"IFCSWEPTDISKSOLID\(#\d+,{re.escape(radii)},", back.read_text().upper())


@pytest.mark.parametrize("scale", [(2, 2, 2), (2, 3, 1)], ids=["equal", "unequal"])
def test_a_stretched_disk_is_no_disk(scale, tmp_path):
    """In a boolean, whose operands are moved before they are written. An equal scale leaves a disk, of a larger radius;
    under another one the section is an ellipse, though its record has a circle."""
    m = Model()
    bar = along(m, m.profile("CIRCLE", 0.5))
    m.part("part", m.mapped(m.map(cut(m, bar, m.box((-3, -3, 3), (3, 3, 9)))), scale))
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    rows = [(meta.id, bytes(blob), None, meta.transforms) for blob, meta in cad.IfcNgeomStream(str(source))]
    expected = math.pi * 0.25 * 3 * math.prod(scale)
    assert abs(mesh_volume(to_glb(source, tmp_path, 3.0))) == pytest.approx(expected, rel=2e-3)
    stats = cad.stream_ngeom_to_step(rows, str(out))
    assert stats["not_exact"] == ({} if scale[0] == scale[1] else {f"boolean:{POLYGON}": 1})
    assert ("SWEPT_DISK_SOLID" in out.read_text()) == (scale[0] == scale[1])


@pytest.mark.parametrize("name", ["circle", "pipe", "I with edges"])
def test_along_a_path(name, tmp_path):
    """A disk along a path stays one of faces in STEP, in which CAD kernels find a solid."""
    m, section = Model(), ROUND[name]
    m.part("part", along(m, section.make(m)))
    source, out = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert (stats["not_brep"], stats["solids_out"]) == ({}, 1)
    assert stats["not_exact"] == {f"sweep:{POLYGON}": 1}
    ((_, volume),) = surfaces(out)
    assert volume == pytest.approx(section.area * 4, rel=2.5e-2)
    assert mesh_volume(to_glb(source, tmp_path, 4.0)) == pytest.approx(section.area * 4, rel=2.5e-2)


def test_members_have_the_outline(tmp_path):
    """The polygon that the member scan gives has points along the arcs."""
    m = Model()
    m.part("U", m.extrusion(ROUND["U tapered"].make(m), depth=DEPTH), at=HERE)
    m.lines[-1] = m.lines[-1].replace("IFCBUILDINGELEMENTPROXY", "IFCBEAM")
    out = tmp_path / "members.jsonl"
    assert cad.scan_ifc_members_to_jsonl(str(m.write(tmp_path / "in.ifc")), str(out)) == 1
    member = json.loads(out.read_text().splitlines()[-1])
    outline = [tuple(p) for p in member["outline"]]
    assert area(outline) == pytest.approx(ROUND["U tapered"].area, rel=1e-3)
