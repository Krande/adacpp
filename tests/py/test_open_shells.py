"""Open shells in cad.stream_step_to_step, stream_step_to_ifc and stream_ifc_to_step.

They used to be written as the closed shell of a solid, and counted as solids. A shell that the source calls open is a
surface in the file as well: SHELL_BASED_SURFACE_MODEL with OPEN_SHELL, IfcShellBasedSurfaceModel with IfcOpenShell. One
that the source calls closed stays a solid, and a gap in it is in `shell_notes`.

The files are made here, of sides of 1 x 2 x 3 blocks, and read back with OCC and with the library's own reader.
"""

import re

import numpy as np
import pytest
import test_ifc_to_step_forms
import test_step_to_step_structure
from ngeom_blob import FACE_BOUND, FACE_SURFACE, PLANE, POLY_LOOP, Ngeom
from test_ifc_to_step_forms import FIXTURES, expanded, rounded_text
from test_step_cavities import refs
from test_step_to_step_structure import AT0, MOVED, RED, TURNED, by_occt, by_stream

from adacpp import cad

SIZE = (1, 2, 3)
THREE = 11.0  # the area of the sides at x = 0, y = 0 and z = 0
WHOLE = 22.0
threads = pytest.mark.parametrize("num_threads", [1, 3])


# -- sources ---------------------------------------------------------------------------------------------------


class Surfaces(test_step_to_step_structure.Model):
    def sides(self, at=0.0, which=(0, 2, 4), size=SIZE):
        faces = self.box((at, 0, 0), size, False)
        return [faces[i] for i in which]

    def shell_of(self, kind, faces):
        return self.add(f"{kind}('',{refs(faces)})")

    def model(self, *shells, name=""):
        return self.add(f"SHELL_BASED_SURFACE_MODEL('{name}',{refs(shells)})")

    def bent(self):
        """A quarter of a cylinder: radius 1, height 3."""
        circle = lambda z: self.add(f"CIRCLE('',#{self.axis((0, 0, z))},1.)")
        low, high = self.edge((1, 0, 0), (0, 1, 0), circle(0)), self.edge((1, 0, 3), (0, 1, 3), circle(3))
        up = [self.edge((1, 0, 0), (1, 0, 3)), self.edge((0, 1, 0), (0, 1, 3))]
        loop = [low, up[1], (high[0], False), (up[0][0], False)]
        return self.face(self.add(f"CYLINDRICAL_SURFACE('',#{self.axis((0, 0, 0))},1.)"), True, loop, False)


ALL = range(6)
# source -> its item, and what is expected: solids, surfaces, open shells, area, notes
STEP = {
    "open": (lambda s: s.model(s.shell_of("OPEN_SHELL", s.sides())), 0, 1, 1, THREE, {}),
    "two open": (
        lambda s: s.model(s.shell_of("OPEN_SHELL", s.sides()), s.shell_of("OPEN_SHELL", s.sides(5, (1,)))),
        *(0, 1, 2, THREE + 6, {}),
    ),
    "open and closed": (
        lambda s: s.model(s.shell_of("OPEN_SHELL", s.sides()), s.shell_of("CLOSED_SHELL", s.sides(5, ALL))),
        *(1, 1, 1, THREE + WHOLE, {}),
    ),
    # they share four edges, which would leave the block without a closed shell if they were one body
    "open on closed": (
        lambda s: s.model(
            s.shell_of("CLOSED_SHELL", s.sides(0, ALL)), s.shell_of("OPEN_SHELL", s.sides(1, (2, 3, 4, 5)))
        ),
        *(1, 1, 1, WHOLE + 10, {}),
    ),
    "oriented": (
        lambda s: s.model(s.add(f"ORIENTED_OPEN_SHELL('',*,#{s.shell_of('OPEN_SHELL', s.sides())},.F.)")),
        *(0, 1, 1, THREE, {}),
    ),
    "bent": (lambda s: s.model(s.shell_of("OPEN_SHELL", [s.bent()])), 0, 1, 1, 1.5 * np.pi, {}),
    "closed in a model": (lambda s: s.model(s.shell_of("CLOSED_SHELL", s.sides(0, ALL))), 1, 0, 0, WHOLE, {}),
    "a gap in a solid": (
        lambda s: s.add(f"MANIFOLD_SOLID_BREP('',#{s.shell_of('CLOSED_SHELL', s.sides())})"),
        *(1, 0, 1, THREE, {"shell:open": 1}),
    ),
    "a gap in a model": (
        lambda s: s.model(s.shell_of("CLOSED_SHELL", s.sides())),
        *(1, 0, 1, THREE, {"shell:open": 1}),
    ),
}
step_sources = pytest.mark.parametrize("source", STEP)


def step_file(path, source):
    s = Surfaces()
    s.part("part", STEP[source][0](s))
    return s.write(path)


def surfaces():
    """The file of the browser's test (tests/fixtures/brep_writer/gen.py)."""
    s = Surfaces()
    s.part("bent", STEP["bent"][0](s))
    model = s.model(s.shell_of("OPEN_SHELL", s.sides(20)), s.shell_of("CLOSED_SHELL", s.sides(25, ALL)), name="both")
    s.paint(model, RED)
    s.part("both", model)
    return s


class Faces(test_ifc_to_step_forms.Model):
    CORNERS = ((0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4), (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6))

    @staticmethod
    def points(at):
        return [(at + x, y, z) for z in (0, SIZE[2]) for y in (0, SIZE[1]) for x in (0, SIZE[0])]

    def sides(self, at=0.0, which=(0, 2, 4)):
        p = [self.point(*q) for q in self.points(at)]
        faces = []
        for side in which:
            loop = self.add(f"IFCPOLYLOOP(({','.join(p[c] for c in self.CORNERS[side])}))")
            faces.append(self.add(f"IFCFACE(({self.add(f'IFCFACEOUTERBOUND({loop},.T.)')}))"))
        return faces

    def shell_of(self, kind, faces):
        return self.add(f"{kind}(({','.join(faces)}))")

    def model(self, *shells):
        return self.add(f"IFCSHELLBASEDSURFACEMODEL(({','.join(shells)}))")

    def by_faces(self, *sets):
        sets = [self.shell_of("IFCCONNECTEDFACESET", s) for s in sets]
        return self.add(f"IFCFACEBASEDSURFACEMODEL(({','.join(sets)}))")

    def tessellated(self, kind, closed, which=(0, 2, 4), at=0.0):
        points = ",".join(f"({x}.,{y}.,{z}.)" for x, y, z in self.points(int(at)))
        points = self.add(f"IFCCARTESIANPOINTLIST3D(({points}))")
        rows = [[c + 1 for c in self.CORNERS[side]] for side in which]
        if kind == "triangles":
            rows = ",".join(f"({a},{b},{c}),({a},{c},{d})" for a, b, c, d in rows)
            return self.add(f"IFCTRIANGULATEDFACESET({points},$,{closed},({rows}),$)")
        faces = [self.add(f"IFCINDEXEDPOLYGONALFACE(({','.join(map(str, r))}))") for r in rows]
        return self.add(f"IFCPOLYGONALFACESET({points},{closed},({','.join(faces)}),$)")


GAP = {"shell:open": 1}
IFC = {
    "open": (lambda m: [m.model(m.shell_of("IFCOPENSHELL", m.sides()))], 0, 1, 1, THREE, {}),
    "two open": (
        lambda m: [m.model(m.shell_of("IFCOPENSHELL", m.sides()), m.shell_of("IFCOPENSHELL", m.sides(5, (1,))))],
        *(0, 1, 2, THREE + 6, {}),
    ),
    "open and closed": (
        lambda m: [m.model(m.shell_of("IFCOPENSHELL", m.sides()), m.shell_of("IFCCLOSEDSHELL", m.sides(5, ALL)))],
        *(1, 1, 1, THREE + WHOLE, {}),
    ),
    "two items": (
        lambda m: [m.brep((0, 0, 0), SIZE), m.model(m.shell_of("IFCOPENSHELL", m.sides(5)))],
        *(1, 1, 1, THREE + WHOLE, {}),
    ),
    "closed in a model": (lambda m: [m.model(m.shell_of("IFCCLOSEDSHELL", m.sides(0, ALL)))], 1, 0, 0, WHOLE, {}),
    "a gap in a model": (lambda m: [m.model(m.shell_of("IFCCLOSEDSHELL", m.sides()))], 1, 0, 1, THREE, GAP),
    "a gap in a solid": (
        lambda m: [m.add(f"IFCFACETEDBREP({m.shell_of('IFCCLOSEDSHELL', m.sides())})")],
        *(1, 0, 1, THREE, GAP),
    ),
    # called neither open nor closed
    "faces": (lambda m: [m.by_faces(m.sides())], 0, 1, 1, THREE, {}),
    "faces that close": (lambda m: [m.by_faces(m.sides(0, ALL))], 1, 0, 0, WHOLE, {}),
    "sets that close together": (lambda m: [m.by_faces(m.sides(), m.sides(0, (1, 3, 5)))], 1, 0, 0, WHOLE, {}),
    "sets apart": (lambda m: [m.by_faces(m.sides(), m.sides(5, ALL))], 1, 1, 1, THREE + WHOLE, {}),
    "faces on a block": (
        lambda m: [m.brep((0, 0, 0), SIZE), m.by_faces(m.sides(1, (2, 3, 4, 5)))],
        *(1, 1, 1, WHOLE + 10, {}),
    ),
    "a face": (lambda m: m.sides(0, (0,)), 0, 1, 1, 6.0, {}),
    **{
        f"{kind} {closed} {'whole' if len(which) == 6 else 'part'}": (
            lambda m, kind=kind, closed=closed, which=which: [m.tessellated(kind, closed, which)],
            *(
                (1, 0, 0, WHOLE, {})
                if len(which) == 6
                else (1, 0, 1, THREE, GAP) if closed == ".T." else (0, 1, 1, THREE, {})
            ),
        )
        for kind in ("triangles", "polygons")
        for closed in ("$", ".F.", ".T.")
        for which in (ALL, (0, 2, 4))
    },
}


def ifc_file(path, source):
    m = Faces()
    m.part("part", *IFC[source][0](m))
    return m.write(path)


# -- reading back ----------------------------------------------------------------------------------------------


def in_metres(path):
    """The shapes that OCC reads, each solid once. The unit is given, as it is else whatever an earlier read left."""
    found = [s.shape for s in cad.read_step_shapes(path.read_bytes(), "M", each_solid_once=True)]
    assert found
    return found


def by_kernel(path):
    """The solids, the open shells and the area, as OCC finds them, and the box."""
    solids = loose = area = 0
    boxes = []
    for shape in in_metres(path):
        # a solid that it finds no closed shell for is a shell, and a shell of one face may be a face
        shells = cad.shells(shape)
        solids += len(cad.solids(shape))
        loose += sum(not cad.shell_closed(s) for s in shells)
        loose += len(cad.faces(shape)) - sum(len(cad.faces(s)) for s in shells)
        area += cad.area(shape)
        boxes.append(np.reshape(cad.bbox(shape), (2, 3)))
    low, high = zip(*boxes)
    return solids, loose, area, np.concatenate([np.min(low, axis=0), np.max(high, axis=0)])


def types(path):
    found = re.findall(r"^#\d+\s*=\s*([A-Za-z_0-9]+)\(", path.read_text(), re.MULTILINE)
    return [t.upper() for t in found]


def counts(stats):
    return stats["solids_in"], stats["solids_out"], stats["surfaces_out"], stats["drop_reasons"]


def check_step(path, stats, solids, surfaces, open_shells, area, notes):
    found = types(path)
    assert found.count("MANIFOLD_SOLID_BREP") == solids
    assert found.count("CLOSED_SHELL") == solids
    assert found.count("SHELL_BASED_SURFACE_MODEL") == surfaces
    assert found.count("OPEN_SHELL") == (open_shells if surfaces else 0)
    assert found.count("ADVANCED_BREP_SHAPE_REPRESENTATION") == (surfaces == 0)
    assert found.count("MANIFOLD_SURFACE_SHAPE_REPRESENTATION") == (solids == 0)
    in_occ = by_kernel(path)
    assert in_occ[:2] == (0 if notes else solids, open_shells)
    assert in_occ[2] == pytest.approx(area, rel=1e-6)
    assert counts(stats) == (solids, solids, surfaces, {})
    assert (stats["shell_notes"], stats["not_brep"]) == (notes, {})
    return in_occ[3]


# -- tests -----------------------------------------------------------------------------------------------------


@threads
@step_sources
def test_step_to_step(source, num_threads, tmp_path):
    src, out, again = step_file(tmp_path / "in.stp", source), tmp_path / "out.stp", tmp_path / "again.stp"
    stats = cad.stream_step_to_step(str(src), str(out), num_threads=num_threads)
    box = check_step(out, stats, *STEP[source][1:])
    assert box == pytest.approx(by_kernel(src)[3], abs=1e-6)
    # the library's own reader finds the same in it
    more = cad.stream_step_to_step(str(out), str(again), num_threads=num_threads)
    assert more["faces_out"] == stats["faces_out"] == stats["faces_in"]
    assert more["surfaces_out"] == stats["surfaces_out"]
    check_step(again, more, *STEP[source][1:])


@step_sources
def test_a_surface_is_never_a_solid_to_the_native_reader(source, tmp_path, monkeypatch):
    """read_step_shapes, asked for native shapes, takes whole solids alone: OCC reads anything else, as before."""
    if not hasattr(cad.StepShapeData, "made_by"):
        pytest.skip("a build without native shapes")
    src, out = step_file(tmp_path / "in.stp", source), tmp_path / "out.stp"
    cad.stream_step_to_step(str(src), str(out))
    as_occ = {path: by_kernel(path) for path in (src, out)}
    monkeypatch.setenv("ADACPP_STEP_SHAPES", "native")
    # the only one of these that is written as a solid that closes, and nothing else
    for path, native in ((src, False), (out, source == "closed in a model")):
        shapes = cad.read_step_shapes(path.read_bytes(), "M")
        assert {s.made_by for s in shapes} == {"native" if native else "occt"}
        assert all(bool(s.reason) != native for s in shapes)
        found = by_kernel(path)
        assert found[:2] == as_occ[path][:2]
        assert found[2] == pytest.approx(as_occ[path][2], rel=1e-9)
        assert found[3] == pytest.approx(as_occ[path][3], abs=1e-6)


@threads
@step_sources
def test_step_to_ifc(source, num_threads, tmp_path):
    src, out, again = step_file(tmp_path / "in.stp", source), tmp_path / "out.ifc", tmp_path / "again.stp"
    _, solids, surfaces, open_shells, area, notes = STEP[source]
    stats = cad.stream_step_to_ifc(str(src), str(out), num_threads=num_threads)
    found = types(out)
    assert found.count("IFCADVANCEDBREP") == found.count("IFCCLOSEDSHELL") == solids
    assert found.count("IFCSHELLBASEDSURFACEMODEL") == surfaces
    assert found.count("IFCOPENSHELL") == (open_shells if surfaces else 0)
    kind = "SurfaceOrSolidModel" if solids and surfaces else "SurfaceModel" if surfaces else "AdvancedBrep"
    assert f"'Body','{kind}'" in out.read_text()
    assert counts(stats) == (solids, solids, surfaces, {})
    # back through the library's IFC reader
    box = check_step(again, cad.stream_ifc_to_step(str(out), str(again)), solids, surfaces, open_shells, area, notes)
    assert box == pytest.approx(by_kernel(src)[3], abs=1e-6)


@pytest.mark.parametrize("source", ["open", "open and closed", "bent"])
def test_ifc_follows_its_schema(source, tmp_path):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    out = tmp_path / "out.ifc"
    cad.stream_step_to_ifc(str(step_file(tmp_path / "in.stp", source)), str(out))
    model = ifcopenshell.open(str(out))
    (surface,) = model.by_type("IfcShellBasedSurfaceModel")
    assert [s.is_a() for s in surface.SbsmBoundary] == ["IfcOpenShell"]
    assert all(f.is_a("IfcAdvancedFace") for f in surface.SbsmBoundary[0].CfsFaces)


@pytest.mark.parametrize("source", IFC)
def test_ifc_to_step(source, tmp_path):
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(ifc_file(tmp_path / "in.ifc", source)), str(out))
    assert (stats["products_total"], stats["products_skipped"]) == (1, 0)
    check_step(out, stats, *IFC[source][1:])


def test_the_files_of_the_browser_test(tmp_path):
    """Written again with tests/fixtures/brep_writer/gen.py, when what is written changes on purpose."""
    source = surfaces().write(tmp_path / "open.step")
    assert source.read_text() == (FIXTURES / "open.step").read_text()
    cad.stream_step_to_ifc(str(source), str(tmp_path / "open.ifc"), num_threads=1)
    cad.stream_ifc_to_step(str(FIXTURES / "open.ifc"), str(tmp_path / "open_again.step"))
    for name, parts in (("open.ifc", expanded), ("open_again.step", str.splitlines)):
        assert parts(rounded_text(tmp_path / name)) == parts(rounded_text(FIXTURES / name)), name


def test_the_exact_surface_stays(tmp_path):
    src, out, ifc = step_file(tmp_path / "in.stp", "bent"), tmp_path / "out.stp", tmp_path / "out.ifc"
    cad.stream_step_to_step(str(src), str(out))
    cad.stream_step_to_ifc(str(src), str(ifc))
    assert types(out).count("CYLINDRICAL_SURFACE") == types(ifc).count("IFCCYLINDRICALSURFACE") == 1
    assert types(out).count("CIRCLE") == types(ifc).count("IFCCIRCLE") == 2


def placed_twice(path):
    """A red surface and a solid, each a part, both in a whole twice."""
    s = Surfaces()
    sheet = s.model(s.shell_of("OPEN_SHELL", s.sides()), name="sheet")
    s.paint(sheet, RED)
    sheet = s.part("sheet", sheet)
    block = s.part("block", s.body("block", SIZE))
    s.part("whole", uses=[(sheet, MOVED), (sheet, TURNED), (block, AT0), (block, MOVED)])
    return s.write(path)


@threads
def test_name_colour_and_places(num_threads, tmp_path):
    src, out, ifc, back = (tmp_path / n for n in ("in.stp", "out.stp", "out.ifc", "back.stp"))
    placed_twice(src)
    stats = cad.stream_step_to_step(str(src), str(out), num_threads=num_threads)
    assert (counts(stats), stats["instances_out"]) == ((1, 1, 1, {}), 4)
    assert "SHELL_BASED_SURFACE_MODEL('sheet'," in out.read_text()
    assert by_stream(out) == by_stream(src)
    assert by_occt(out) == by_occt(src)
    assert sum(colours == ((1.0, 0.0, 0.0, 1.0),) for *_, colours in by_occt(out)) == 2
    # each part has the representation of its kind
    kinds = types(out)
    assert (
        kinds.count("MANIFOLD_SURFACE_SHAPE_REPRESENTATION") == kinds.count("ADVANCED_BREP_SHAPE_REPRESENTATION") == 1
    )

    assert counts(cad.stream_step_to_ifc(str(src), str(ifc), num_threads=num_threads)) == (1, 1, 1, {})
    stats = cad.stream_ifc_to_step(str(ifc), str(back))
    # a product for each place
    assert counts(stats) == (2, 2, 2, {})
    assert sum(cad.area(s) for s in in_metres(back)) == pytest.approx(2 * THREE + 2 * WHOLE)
    coloured = lambda path: sorted((lo, hi, c) for _, lo, hi, c in by_occt(path))
    assert coloured(back) == coloured(src)


def test_baked_places(tmp_path, monkeypatch):
    monkeypatch.setenv("ADACPP_STEP_BAKE_INSTANCES", "1")
    src, out = placed_twice(tmp_path / "in.stp"), tmp_path / "out.stp"
    stats = cad.stream_step_to_step(str(src), str(out))
    assert (counts(stats), stats["instances_out"]) == ((1, 1, 1, {}), 4)
    assert by_kernel(out)[:2] == (2, 2)
    assert types(out).count("MANIFOLD_SURFACE_SHAPE_REPRESENTATION") == 2


def test_a_surface_and_a_solid_in_one_part(tmp_path):
    s = Surfaces()
    s.part("part", s.model(s.shell_of("OPEN_SHELL", s.sides(5))), s.body("block", SIZE))
    out = tmp_path / "out.stp"
    stats = cad.stream_step_to_step(str(s.write(tmp_path / "in.stp")), str(out))
    assert counts(stats) == (1, 1, 1, {})
    assert by_kernel(out)[:2] == (1, 1)
    kinds = types(out)  # neither of the kinds for one form holds both
    assert "MANIFOLD_SURFACE_SHAPE_REPRESENTATION" not in kinds and "ADVANCED_BREP_SHAPE_REPRESENTATION" not in kinds


def test_mapped_and_mirrored(tmp_path):
    m = Faces()
    surface = m.paint(m.model(m.shell_of("IFCOPENSHELL", m.sides())), RED)
    source = m.map(surface)
    m.part("part", m.mapped(source, move=(10, 0, 0)), m.mapped(source, (-1, 1, 1)))
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(m.write(tmp_path / "in.ifc")), str(out))
    assert counts(stats) == (0, 0, 1, {})
    solids, shells, area, box = by_kernel(out)
    assert (solids, shells, area) == (0, 2, pytest.approx(2 * THREE))
    assert box == pytest.approx([-1, 0, 0, 11, 2, 3], abs=1e-6)
    assert [c for *_, c in by_occt(out)] == [((1.0, 0.0, 0.0, 1.0),)] * 2


@pytest.mark.parametrize("apart", [False, True])
def test_three_sheets_on_an_edge(apart, tmp_path):
    """More than two faces of one shell on an edge are noted; three shells that meet there are not."""
    s = Surfaces()
    faces = [*s.sides(0, (0,)), *s.sides(0, (2,)), *s.sides(-1, (2,))]  # all with the edge x = y = 0
    shells = [[f] for f in faces] if apart else [faces]
    s.part("part", s.model(*(s.shell_of("OPEN_SHELL", f) for f in shells)))
    out = tmp_path / "out.stp"
    stats = cad.stream_step_to_step(str(s.write(tmp_path / "in.stp")), str(out))
    assert counts(stats) == (0, 0, 1, {})
    assert stats["shell_notes"] == ({} if apart else {"shell:edge-of-more-than-two-faces": 1})
    assert sum(cad.area(s) for s in in_metres(out)) == pytest.approx(12)
    # the edge is one record for all three
    assert types(out).count("EDGE_CURVE") == 10


def test_a_face_turned_against_the_others(tmp_path):
    s = Surfaces()
    loop = [s.edge(p, q) for p, q in (((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (0, 0, 0)))]
    plane = s.add(f"PLANE('',#{s.axis((0, 0, 0))})")
    # its second face runs along the shared edge in the same direction
    other = [loop[0], s.edge((1, 0, 0), (0, -1, 0)), s.edge((0, -1, 0), (0, 0, 0))]
    faces = [s.face(plane, True, loop, False), s.face(plane, False, other, False)]
    s.part("part", s.model(s.shell_of("OPEN_SHELL", faces)))
    stats = cad.stream_step_to_step(str(s.write(tmp_path / "in.stp")), str(tmp_path / "out.stp"))
    assert counts(stats) == (0, 0, 1, {})
    assert stats["shell_notes"] == {"shell:faces-turned-against-each-other": 1}


def test_parity_counts_the_surfaces(tmp_path):
    found = cad.step_parity(str(placed_twice(tmp_path / "in.stp")))
    assert (found["solids_in"], found["total_instances"]) == (1, 4)
    for fmt in ("ifc", "step"):
        assert [found[fmt][k] for k in ("solids_out", "surfaces_out", "instances")] == [1, 1, 4]


def test_a_record_stays_a_solid(tmp_path):
    """A record doesn't say whether its faces are a closed shell: a gap is noted, as in a solid of a file."""
    g = Ngeom()
    corners = np.array([(0, 0, 0), (1, 0, 0), (1, 2, 0), (0, 2, 0)], float)
    loop = g.add(POLY_LOOP, np.int32(4).tobytes() + corners.tobytes())
    bound = g.add(FACE_BOUND, np.array([loop, 1], np.int32).tobytes())
    plane = g.add(PLANE, np.int32(g.placement3()).tobytes())
    blob = g.blob(g.add(FACE_SURFACE, np.array([plane, 1, 1, bound], np.int32).tobytes()))
    stats = cad.stream_ngeom_to_step([("face", blob)], str(tmp_path / "out.stp"))
    assert (stats["solids_in"], stats["solids_out"], stats["shell_notes"]) == (1, 1, {"shell:open": 1})
    assert types(tmp_path / "out.stp").count("MANIFOLD_SOLID_BREP") == 1
