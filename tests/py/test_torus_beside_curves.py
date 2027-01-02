"""Loops on a torus that run the wrong way round, where the faces beside it have edges on conics, polylines and trimmed
curves, and where the torus is a trimmed or an offset surface or in an ORIENTED_FACE.

Which way a loop has to run follows from the faces beside it, so their edges and the sides of all faces have to be read
right. The solid is a barrel, the outer band of a torus between two disks, with a part of a cone on top."""

import math
import re

import numpy as np
import pytest
from round_solids import Step
from test_round_faces import TRACKS, convert, mesh_volume
from test_step_cavities import refs
from test_step_edge_curves import CUTS, C, Cone, S, in_occ, over
from test_turned_torus_loops import flat_ring

from adacpp import cad

MAJOR, MINOR, H = 0.8, 0.25, 0.15  # its largest circles at the height H have the radius 1
BARREL = 2 * over(H, lambda z: math.pi * (MAJOR + np.sqrt(MINOR**2 - z * z)) ** 2)
TOLD = {False: {}, True: {"shell:loop-turned": 2}}


class Barrel(Cone):
    def __init__(self, mirror):
        super().__init__()
        self.mirror = mirror
        self.turn = np.array([[0, 0.6, 0.8], [1, 0, 0], [0, 0.8, -0.6]]) @ np.diag([1, 1, -1 if mirror else 1])
        self.turn *= np.linalg.det(self.turn) * (-1 if mirror else 1)
        self.by = np.array([5, 6, 7])

    def axes(self, at, z, x, curve=False):
        """A curve runs round its z, which a mirror turns against its two other axes."""
        return self.place(at, np.multiply(z, -1 if curve and self.mirror else 1), x)

    def bound(self, *edges, right=True):
        uses = [self.add(f"ORIENTED_EDGE('',*,*,#{e},.{'FT'[along]}.)") for e, along in edges]
        loop = self.add(f"EDGE_LOOP('',{refs(uses)})")
        return self.add(f"FACE_BOUND('',#{loop},.{'FT'[right != self.mirror]}.)")

    def circle(self, z, trimmed=False):
        up = -1 if trimmed else 1
        curve = self.add(f"CIRCLE('',#{self.axes((0, 0, z), (0, 0, up), (1, 0, 0), curve=True)},1.)")
        return self.add(f"TRIMMED_CURVE('',#{curve},(0.),(1.),.F.,.PARAMETER.)") if trimmed else curve

    def edge(self, a, b, curve):
        return self.add(f"EDGE_CURVE('',#{a},#{b},#{curve},.T.)")

    def face(self, bounds, surface, same=True):
        return self.add(f"ADVANCED_FACE('',{refs(bounds)},#{surface},.{'FT'[same]}.)")

    def torus(self, written, loops, turned):
        """`loops`: the edges of each bound, and `written`: how the face is in the file."""
        inner = MINOR - 0.05 if written == "offset" else MINOR + 0.05 if written == "offset of a turned one" else MINOR
        place = self.axes((0, 0, -H), (0, 0, 1), (1, 0, 0))
        surface = self.add(f"TOROIDAL_SURFACE('',#{place},{MAJOR},{inner!r})")
        against = written in ("trimmed", "offset of a turned one")
        if against:
            surface = self.add(f"RECTANGULAR_TRIMMED_SURFACE('',#{surface},0.,6.2831853,0.,6.2831853,.F.,.T.)")
        if "offset" in written:
            surface = self.add(f"OFFSET_SURFACE('',#{surface},0.05,.F.)")
        other = written == "oriented"
        bounds = [self.bound(*edges, right=(turned == other)) for edges in loops]
        face = self.face(bounds, surface, same=not (against or other))
        return self.add(f"ORIENTED_FACE('',*,#{face},.F.)") if other else face

    def solid(self, kind, written, turned, polyline=False, trimmed=False):
        low, high = (C, -S, 0), (C, S, 0)
        v0, v1, under = (self.add(f"VERTEX_POINT('',#{self.at(p)})") for p in (low, high, (1, 0, -2 * H)))
        at, z, x, sizes = CUTS[kind]["curve"]
        points, up = self.points(kind, 400)  # `up`: it goes from low to high
        if polyline:
            curve = self.polyline(points)
        else:
            curve = self.add(f"{kind}('',#{self.axes(at, z, x, curve=True)},{','.join(map(repr, sizes))})")
        cut = self.edge(*((v0, v1) if up else (v1, v0)), curve)
        right = CUTS[kind]["side"] > 0  # the cone has the arc through (1, 0, 0), from low to high
        arc = self.edge(*((v0, v1) if right else (v1, v0)), self.circle(0, trimmed))
        rest = self.edge(*((v1, v0) if right else (v0, v1)), self.circle(0, trimmed))
        chord = self.edge(v0, v1, self.line(low, high))
        bottom = self.edge(under, under, self.circle(-2 * H, trimmed))
        plane = CUTS[kind]
        cone = self.axes((0, 0, 0), (0, 0, -1), (1, 0, 0))
        faces = [
            self.torus(written, [[(rest, False), (arc, False)], [(bottom, True)]], turned),
            self.face(
                [self.bound((arc, True), (cut, up != right))],
                self.add(f"CONICAL_SURFACE('',#{cone},1.,{math.atan(0.5)!r})"),
            ),
            self.face(
                [self.bound((cut, up == right), (chord, not right))],
                self.add(f"PLANE('',#{self.axes((C, 0, 0), plane['normal'], plane['along'])})"),
            ),
            self.face(
                [self.bound((rest, True), (chord, right))],
                self.add(f"PLANE('',#{self.axes((0, 0, 0), (0, 0, 1), (1, 0, 0))})"),
            ),
            self.face(
                [self.bound((bottom, False))],
                self.add(f"PLANE('',#{self.axes((0, 0, -2 * H), (0, 0, -1), (1, 0, 0))})"),
            ),
        ]
        shell = self.add(f"CLOSED_SHELL('',{refs(faces)})")
        return self.add(f"MANIFOLD_SOLID_BREP('',#{shell})")


def check(model, solid, volume, turned, tmp_path):
    model.part("part", solid)
    source, step, ifc, back = (tmp_path / name for name in ("in.stp", "out.stp", "out.ifc", "back.stp"))
    model.write(source)
    for track in TRACKS:
        points, triangles, _ = convert(source, tmp_path / "out.glb", track, 3.0)
        assert mesh_volume(points, triangles) == pytest.approx(volume, rel=5e-3)
    for stats in (cad.stream_step_to_step(str(source), str(step)), cad.stream_step_to_ifc(str(source), str(ifc))):
        assert (stats["shell_notes"], stats["drop_reasons"], stats["edges_straightened"]) == (TOLD[turned], {}, {})
    assert cad.stream_ifc_to_step(str(ifc), str(back))["shell_notes"] == {}  # what was turned is written right
    for path in (step, back):
        assert in_occ(path) == pytest.approx(volume, rel=2e-3)


WRITTEN = ["as it is", "oriented", "trimmed", "offset", "offset of a turned one"]


@pytest.mark.parametrize("turned", [False, True], ids=["right", "turned"])
@pytest.mark.parametrize("mirror", [False, True], ids=["as built", "mirrored"])
@pytest.mark.parametrize("written", WRITTEN)
def test_torus_written_otherwise(written, mirror, turned, tmp_path):
    m = Barrel(mirror)
    check(m, m.solid("HYPERBOLA", written, turned), BARREL + CUTS["HYPERBOLA"]["volume"], turned, tmp_path)


@pytest.mark.parametrize("turned", [False, True], ids=["right", "turned"])
@pytest.mark.parametrize("mirror", [False, True], ids=["as built", "mirrored"])
@pytest.mark.parametrize("trimmed", [False, True], ids=["circles", "trimmed circles"])
@pytest.mark.parametrize("polyline", [False, True], ids=["conic", "polyline"])
@pytest.mark.parametrize("kind", CUTS)
def test_edges_of_the_faces_beside(kind, polyline, trimmed, mirror, turned, tmp_path):
    m = Barrel(mirror)
    solid = m.solid(kind, "oriented", turned, polyline, trimmed)
    check(m, solid, BARREL + CUTS[kind]["volume"], turned, tmp_path)


@pytest.mark.parametrize("mirror", [False, True], ids=["as built", "mirrored"])
def test_torus_alone_in_an_oriented_face(mirror, tmp_path):
    """Nothing is beside it. Its normal is turned twice, and so it looks outwards."""
    m = Barrel(mirror)
    surface = m.add(f"TOROIDAL_SURFACE('',#{m.axes((0, 0, 0), (0, 0, 1), (1, 0, 0))},{MAJOR},{MINOR})")
    corner = m.add(f"VERTEX_POINT('',#{m.at((MAJOR + MINOR, 0, 0))})")
    wide = m.add(f"CIRCLE('',#{m.axes((0, 0, 0), (0, 0, 1), (1, 0, 0), curve=True)},{MAJOR + MINOR!r})")
    thin = m.add(f"CIRCLE('',#{m.axes((MAJOR, 0, 0), (0, -1, 0), (1, 0, 0), curve=True)},{MINOR})")
    u, v = (m.edge(corner, corner, c) for c in (wide, thin))
    loops = [m.bound((u, True), (v, True), (u, False), (v, False), right=False)]
    face = m.face(loops, surface, same=False)
    shell = m.add(f"CLOSED_SHELL('',(#{m.add(f'ORIENTED_FACE({chr(39) * 2},*,#{face},.F.)')}))")
    check(m, m.add(f"MANIFOLD_SOLID_BREP('',#{shell})"), 2 * math.pi**2 * MAJOR * MINOR**2, False, tmp_path)


@pytest.mark.parametrize("turned", [False, True], ids=["right", "turned"])
def test_oriented_torus_around_a_cavity(turned, tmp_path):
    """A ring is left out of a cylinder: all its faces are turned once more, by the shell."""
    f = Step()
    z = np.array((0.0, 0.0, 1.0))
    (flat, torus), volume, _ = flat_ring(f, (0, 0, 0), torus=(turned, turned))
    text = f.lines[int(torus[1:]) - 1]
    loops, surface = text[len("ADVANCED_FACE('',(") : -len(",.T.)")].split("),")
    other = [f.add(f.lines[int(b[1:]) - 1].replace(".T.", ".F.")) for b in loops.split(",")]
    inner = f.add(f"ADVANCED_FACE('',({','.join(other)}),{surface},.F.)")
    torus = f.add(f"ORIENTED_FACE('',*,{inner},.F.)")
    low, high = -2 * z, 2 * z
    outer = [
        f.face(f.surface("PLANE", low, -z), [(low, z, 3.0, False)]),
        f.face(f.surface("PLANE", high, z), [(high, z, 3.0, True)]),
        f.face(f.surface("CYLINDRICAL_SURFACE", low, z, 3.0), [(low, z, 3.0, True), (high, z, 3.0, False)]),
    ]
    shell = f.add(f"CLOSED_SHELL('',({flat},{torus}))")
    cavity = f.add(f"ORIENTED_CLOSED_SHELL('',*,{shell},.F.)")
    source = tmp_path / "ring.step"
    f.write(source, outer)
    text = source.read_text()
    (solid,) = re.findall(r"MANIFOLD_SOLID_BREP\('solid',#\d+\)", text)
    source.write_text(
        text.replace(solid, solid.replace("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS")[:-1] + f",({cavity}))")
    )
    for track in TRACKS:
        points, triangles, _ = convert(source, tmp_path / "ring.glb", track, 3.0)
        assert mesh_volume(points, triangles) * 1e9 == pytest.approx(36 * math.pi - volume, rel=5e-3)
    stats = cad.stream_step_to_step(str(source), str(tmp_path / "out.stp"))
    assert (stats["shell_notes"], stats["drop_reasons"]) == (TOLD[turned], {})
    assert in_occ(tmp_path / "out.stp") * 1e9 == pytest.approx(36 * math.pi - volume, rel=2e-3)
