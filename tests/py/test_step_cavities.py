"""Cavities of STEP solids: what the direction flag of an ORIENTED_CLOSED_SHELL does to the faces of its shell.

A cavity is a shell whose faces look into the cavity. BREP_WITH_VOIDS gives it either as a shell that looks that
way itself, with the flag .T., or as one that looks outwards, with the flag .F., which turns every face of it. The
flag used to be dropped, so a cavity of the second kind added its volume where it had to take it away.

The files are made here face by face. Every second face is written with its loop the other way round and its bound
.F., and the planes all point along +x, +y or +z, so half of the faces have the sense .F.: turning a face is not
the same as setting its flags. The expected volumes are worked out from the sizes.
"""

import json
import math
import struct

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")

FACE_SURFACE = 65  # record tag of a face
SIDE = 5.0
OUTER = SIDE**3

# what a cavity is made of, its centre, its volume and its number of faces
BOX = (("box", (1, 1, 1), (1, 2, 2)), (1.5, 2, 2), 4.0, 6)
SLAB = (("box", (2.5, 3.25, 1.5), (1.5, 1, 1)), (3.25, 3.75, 2), 1.5, 6)
CYLINDER = (("cylinder", (3.5, 1.5, 1.25), 0.5, 2), (3.5, 1.5, 2.25), math.pi / 2, 3)
SPHERE = (("sphere", (3.5, 1.5, 3.5), 0.5), (3.5, 1.5, 3.5), math.pi / 6, 2)

CAVITIES = {"one": [BOX], "two": [BOX, SLAB], "cylinder": [CYLINDER], "sphere": [SPHERE], "mixed": [BOX, SLAB, SPHERE]}
FLAT = ["one", "two"]

every = pytest.mark.parametrize("name", list(CAVITIES))
flags = pytest.mark.parametrize("flag", ["F", "T"])

HEADER = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1=APPLICATION_CONTEXT('automotive design');
#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);
#3=PRODUCT_CONTEXT('',#1,'mechanical');
#4=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');
#5=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));
#6=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#7=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#8=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),#5,'distance_accuracy_value','');
#9=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#8))GLOBAL_UNIT_ASSIGNED_CONTEXT((#5,#6,#7))REPRESENTATION_CONTEXT('',''));
"""


def refs(ids):
    return "(" + ",".join(f"#{i}" for i in ids) + ")"


def turned(loop):
    """The loop the other way round: of points, or of (edge, forward)."""
    return [(e[0], not e[1]) if len(e) == 2 else e for e in reversed(loop)]


class Step:
    def __init__(self, poly=False):
        self.lines, self.poly, self.edges, self.faces = [], poly, {}, 0

    def add(self, body):
        self.lines.append(f"#{len(self.lines) + 10}={body};")
        return len(self.lines) + 9

    def triple(self, kind, v):
        return self.add(f"{kind}('',({','.join(f'{float(x):.9f}' for x in v)}))")

    def axis(self, at, z=(0, 0, 1), x=(1, 0, 0)):
        at, z, x = self.triple("CARTESIAN_POINT", at), self.triple("DIRECTION", z), self.triple("DIRECTION", x)
        return self.add(f"AXIS2_PLACEMENT_3D('',#{at},#{z},#{x})")

    def edge(self, p, q, curve=None):
        """The edge from p to q as (edge, forward): one entity for both faces at a straight edge."""
        if curve is None and (q, p) in self.edges:
            return self.edges[q, p], False
        if curve is None:
            along = np.subtract(q, p)
            way = self.triple("DIRECTION", along / np.linalg.norm(along))
            way = self.add(f"VECTOR('',#{way},1.)")
            curve = self.add(f"LINE('',#{self.triple('CARTESIAN_POINT', p)},#{way})")
        ends = [self.add(f"VERTEX_POINT('',#{self.triple('CARTESIAN_POINT', v)})") for v in (p, q)]
        self.edges[p, q] = self.add(f"EDGE_CURVE('',#{ends[0]},#{ends[1]},#{curve},.T.)")
        return self.edges[p, q], True

    def face(self, surface, sense, loop, inwards):
        """A face whose loop runs counter-clockwise about its normal, turned if it has to look `inwards`."""
        if inwards:
            sense, loop = not sense, turned(loop)
        bound = self.faces % 2 == 0
        self.faces += 1
        if not bound:
            loop = turned(loop)
        if len(loop[0]) == 3:
            loop = self.add(f"POLY_LOOP('',{refs([self.triple('CARTESIAN_POINT', p) for p in loop])})")
        else:
            loop = [self.add(f"ORIENTED_EDGE('',*,*,#{e},.{'FT'[way]}.)") for e, way in loop]
            loop = self.add(f"EDGE_LOOP('',{refs(loop)})")
        bound = self.add(f"FACE_OUTER_BOUND('',#{loop},.{'FT'[bound]}.)")
        return self.add(f"ADVANCED_FACE('',(#{bound}),#{surface},.{'FT'[sense]}.)")

    def box(self, lo, size, inwards, n=1):
        """The six sides of a box, each in n by n squares."""
        faces = []
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            for side in (0, 1):
                for i in range(n * n):
                    corners = []
                    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)) if side else ((0, 0), (0, 1), (1, 1), (1, 0)):
                        p = [float(x) for x in lo]
                        p[a] += side * size[a]
                        p[b] += (i % n + u) * size[b] / n
                        p[c] += (i // n + v) * size[c] / n
                        corners.append(tuple(p))
                    plane = self.add(f"PLANE('',#{self.axis(corners[0], np.eye(3)[a], np.eye(3)[b])})")
                    if not self.poly:
                        corners = [self.edge(p, q) for p, q in zip(corners, corners[1:] + corners[:1])]
                    faces.append(self.face(plane, side == 1, corners, inwards))
        return faces

    def cylinder(self, at, r, height, inwards):
        x, y, z = at
        rings = []
        for level in (z, z + height):
            p = (x + r, y, level)
            rings.append(self.edge(p, p, self.add(f"CIRCLE('',#{self.axis((x, y, level))},{r})")))
        seam = self.edge((x + r, y, z), (x + r, y, z + height))
        side = self.add(f"CYLINDRICAL_SURFACE('',#{self.axis(at)},{r})")
        low, high = [self.add(f"PLANE('',#{self.axis((x, y, level))})") for level in (z, z + height)]
        return [
            self.face(side, True, [rings[0], seam, *turned([seam, rings[1]])], inwards),
            self.face(high, True, [rings[1]], inwards),
            self.face(low, False, turned([rings[0]]), inwards),
        ]

    def sphere(self, at, r, inwards):
        """Two halves, between the meridians at +x and at -x."""
        x, y, z = at
        surface = self.add(f"SPHERICAL_SURFACE('',#{self.axis(at)},{r})")
        up = []
        for side in (1, -1):
            circle = self.add(f"CIRCLE('',#{self.axis(at, (0, -side, 0), (side, 0, 0))},{r})")
            up.append(self.edge((x, y, z - r), (x, y, z + r), circle))
        return [self.face(surface, True, [up[1 - i], *turned([up[i]])], inwards) for i in (0, 1)]

    def shell(self, form, inwards=False, kind="CLOSED_SHELL", **more):
        return self.add(f"{kind}('',{refs(getattr(self, form[0])(*form[1:], inwards, **more))})")

    def oriented(self, shell, flag):
        return self.add(f"ORIENTED_CLOSED_SHELL('',*,#{shell},.{flag}.)")

    def colour(self, item, rgb):
        rgb = self.add(f"COLOUR_RGB('',{','.join(map(str, map(float, rgb)))})")
        style = self.add(f"FILL_AREA_STYLE_COLOUR('',#{rgb})")
        style = self.add(f"FILL_AREA_STYLE('',(#{style}))")
        style = self.add(f"SURFACE_STYLE_FILL_AREA(#{style})")
        style = self.add(f"SURFACE_SIDE_STYLE('',(#{style}))")
        style = self.add(f"SURFACE_STYLE_USAGE(.BOTH.,#{style})")
        style = self.add(f"PRESENTATION_STYLE_ASSIGNMENT((#{style}))")
        styled = self.add(f"STYLED_ITEM('',(#{style}),#{item})")
        self.add(f"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',(#{styled}),#9)")

    def product(self, name, representation):
        product = self.add(f"PRODUCT('{name}','{name}','',(#3))")
        self.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{product}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
        definition = self.add(f"PRODUCT_DEFINITION('design','',#{formation},#4)")
        shape = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{representation})")
        return definition

    def save(self, path, item, place=None):
        """The file of one item, placed by an assembly if there is a `place` (4x4, rigid)."""
        origin = self.axis((0, 0, 0))
        kind = "MANIFOLD_SURFACE_SHAPE" if self.lines[item - 10].count("SURFACE_MODEL") else "ADVANCED_BREP_SHAPE"
        rep = self.add(f"{kind}_REPRESENTATION('',(#{origin},#{item}),#9)")
        part = self.product("part", rep)
        if place is not None:
            spot = self.axis(place[:3, 3], place[:3, 2], place[:3, 0])
            world = self.add(f"SHAPE_REPRESENTATION('',(#{origin},#{spot}),#9)")
            whole = self.product("whole", world)
            move = self.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{origin},#{spot})")
            relation = self.add(
                f"(REPRESENTATION_RELATIONSHIP('','',#{rep},#{world})REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"
                f"(#{move})SHAPE_REPRESENTATION_RELATIONSHIP())"
            )
            usage = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','part','',#{whole},#{part},$)")
            usage = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{usage})")
            self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{relation},#{usage})")
        path.write_text(HEADER + "\n".join(self.lines) + "\nENDSEC;\nEND-ISO-10303-21;\n")
        return path


def solid(s, name, flag):
    """A box with the cavities `name`: their shells look outwards if the flag has to turn them."""
    shells = [s.oriented(s.shell(form, inwards=flag == "T"), flag) for form, *_ in CAVITIES[name]]
    return s.add(f"BREP_WITH_VOIDS('solid',#{s.shell(('box', (0, 0, 0), (SIDE,) * 3))},{refs(shells)})")


def volume_of(name):
    return OUTER - sum(volume for _, _, volume, _ in CAVITIES[name])


def faces_of(name):
    return 6 + sum(n for *_, n in CAVITIES[name])


# -- measuring -------------------------------------------------------------------------------------------


def triangles(positions, indices):
    return np.array(positions, float).reshape(-1, 3)[np.array(indices, int).reshape(-1, 3)]


def volume(t):
    return float(np.sum(t[:, 0] * np.cross(t[:, 1], t[:, 2]))) / 6.0


def check(t, name, place=None):
    """The volume, and that each triangle looks out of the box or into the cavity it belongs to."""
    if place is not None:
        back = np.linalg.inv(place)
        t = t @ back[:3, :3].T + back[:3, 3]
        if np.linalg.det(place[:3, :3]) < 0:
            t = t[:, ::-1]
    assert volume(t) == pytest.approx(volume_of(name), abs=0.01)
    middle = t.mean(axis=1)
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    outside = (np.minimum(middle, SIDE - middle) < 1e-4).any(axis=1)
    centres = np.array([centre for _, centre, _, _ in CAVITIES[name]], float)
    nearest = centres[np.argmin(np.linalg.norm(middle[:, None] - centres[None], axis=2), axis=1)]
    out = np.einsum("ij,ij->i", normal, middle - SIDE / 2)
    into = np.einsum("ij,ij->i", normal, nearest - middle)
    assert outside.any() and (~outside).any()
    assert (np.where(outside, out, into) > -1e-5).all()  # but for slivers at the poles of a sphere


def planes(t):
    """The number of planes that the triangles lie in: the faces of a solid whose faces are all plane."""
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    key = np.column_stack([normal, np.einsum("ij,ij->i", normal, t[:, 0])])
    return len(np.unique(np.round(key, 3) + 0.0, axis=0))


def glb(path):
    """The triangles of a GLB, its number of face regions and the colours of its materials."""
    data = path.read_bytes()
    (size,) = struct.unpack_from("<I", data, 12)
    doc, start = json.loads(data[20 : 20 + size]), 28 + size
    found = []

    def read(accessor, kind, width):
        a = doc["accessors"][accessor]
        view = doc["bufferViews"][a["bufferView"]]
        at = start + view.get("byteOffset", 0) + a.get("byteOffset", 0)
        assert view.get("byteStride", width * np.dtype(kind).itemsize) == width * np.dtype(kind).itemsize
        return np.frombuffer(data, kind, a["count"] * width, at)

    def walk(node, above):
        node = doc["nodes"][node]
        assert not {"translation", "rotation", "scale"} & set(node)
        here = above @ np.array(node.get("matrix", np.eye(4).ravel()), float).reshape(4, 4).T
        for p in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            kind = {5123: "<u2", 5125: "<u4"}[doc["accessors"][p["indices"]]["componentType"]]
            t = triangles(read(p["attributes"]["POSITION"], "<f4", 3), read(p["indices"], kind, 1))
            found.append(t @ here[:3, :3].T + here[:3, 3])
        for child in node.get("children", []):
            walk(child, here)

    for node in doc["scenes"][0]["nodes"]:
        walk(node, np.eye(4))
    extras = doc["scenes"][0].get("extras", {})
    regions = [len(r) for k, v in extras.items() if k.startswith("face_ranges_node") for r in v.values()]
    colours = [m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in doc.get("materials", [])]
    return np.concatenate(found), sum(regions), colours


FINE = {"deflection": 1e-3, "angular_deg": 5.0}


def to_glb(src, out):
    cad.stream_step_to_glb(str(src), str(out), **FINE, num_threads=1, meshopt=False, model_scale=1.0, face_regions=True)
    return glb(out)


def to_mesh(src, out):
    """The triangles of the STL or the OBJ file of a STEP file."""
    fmt = out.suffix[1:]
    assert cad.stream_step_to_mesh(str(src), str(out), fmt, **FINE, num_threads=1) > 0
    return read_mesh(out)


def read_mesh(path):
    if path.suffix == ".stl":
        data = path.read_bytes()
        (n,) = struct.unpack_from("<I", data, 80)
        rows = np.frombuffer(data, np.uint8, n * 50, 84).reshape(n, 50)
        return rows[:, 12:48].copy().view("<f4").reshape(n, 3, 3).astype(float)
    rows = [line.split() for line in path.read_text().splitlines()]
    corners = [[float(x) for x in r[1:4]] for r in rows if r and r[0] == "v"]
    return triangles(corners, [[int(x.split("/")[0]) - 1 for x in r[1:]] for r in rows if r and r[0] == "f"])


def occt(path):
    """The volume, the number of faces and the triangles of the one solid of a STEP file, by OCCT."""
    shapes = [s.shape for s in cad.read_step_shapes(path.read_bytes(), "M")]
    shape = max(shapes, key=lambda s: len(cad.faces(s)))  # a coloured solid may be listed a second time
    mesh = cad.tessellate(shape, 1e-3)
    return cad.volume(shape), len(cad.faces(shape)), triangles(mesh.positions, mesh.indices)


def face_records(blob):
    blob = bytes(blob)
    (n,) = struct.unpack_from("<i", blob, 12)
    at, found = 16, 0
    for _ in range(n):
        tag, size = struct.unpack_from("<ii", blob, at)
        found += tag == FACE_SURFACE
        at += 8 + size
    return found


TURN = np.eye(4)
TURN[:3, :3] = [[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]]
TURN[:3, 3] = 7, -3, 2
MIRROR = TURN @ np.diag([-1.0, 1, 1, 1])


# -- the file itself -------------------------------------------------------------------------------------


@every
@flags
def test_the_files_are_what_they_say(name, flag, tmp_path):
    """OCCT finds the expected volume in the files the other tests read."""
    s = Step()
    found, faces, t = occt(s.save(tmp_path / "in.stp", solid(s, name, flag)))
    assert (found, faces) == (pytest.approx(volume_of(name), rel=1e-6), faces_of(name))
    check(t, name)


# -- every output of the reader --------------------------------------------------------------------------


@every
@flags
def test_glb(name, flag, tmp_path):
    s = Step()
    t, regions, _ = to_glb(s.save(tmp_path / "in.stp", solid(s, name, flag)), tmp_path / "out.glb")
    assert regions == faces_of(name)
    check(t, name)


@pytest.mark.parametrize("ext", ["stl", "obj"])
@every
@flags
def test_stl_and_obj(name, flag, ext, tmp_path):
    s = Step()
    t = to_mesh(s.save(tmp_path / "in.stp", solid(s, name, flag)), tmp_path / f"out.{ext}")
    check(t, name)
    if name in FLAT:
        assert planes(t) == faces_of(name)


@pytest.mark.parametrize("name", FLAT)
@flags
def test_faces_given_by_polygons(name, flag, tmp_path):
    s = Step(poly=True)
    src = s.save(tmp_path / "in.stp", solid(s, name, flag))
    t, regions, _ = to_glb(src, tmp_path / "out.glb")
    assert regions == planes(t) == faces_of(name)
    check(t, name)
    stats = cad.stream_step_to_step(str(src), str(tmp_path / "out.stp"), num_threads=1)
    assert (stats["faces_out"], stats["drop_reasons"]) == (faces_of(name), {})
    check(to_mesh(tmp_path / "out.stp", tmp_path / "out.stl"), name)


@every
@flags
def test_step(name, flag, tmp_path):
    s, out = Step(), tmp_path / "out.stp"
    src = s.save(tmp_path / "in.stp", solid(s, name, flag))
    stats = cad.stream_step_to_step(str(src), str(out), num_threads=1)
    assert (stats["faces_out"], stats["drop_reasons"]) == (faces_of(name), {})
    found, faces, t = occt(out)
    assert (found, faces) == (pytest.approx(volume_of(name), rel=1e-6), faces_of(name))
    check(t, name)


@every
@flags
def test_ifc(name, flag, tmp_path):
    s, out = Step(), tmp_path / "out.ifc"
    src = s.save(tmp_path / "in.stp", solid(s, name, flag))
    stats = cad.stream_step_to_ifc(str(src), str(out), num_threads=1)
    assert (stats["faces_out"], stats["drop_reasons"]) == (faces_of(name), {})
    cad.stream_ifc_to_glb(str(out), str(tmp_path / "out.glb"), **FINE, num_threads=1, meshopt=False, model_scale=1.0)
    check(glb(tmp_path / "out.glb")[0], name)


@every
@flags
def test_records_and_meshes(name, flag, tmp_path):
    s = Step()
    src = str(s.save(tmp_path / "in.stp", solid(s, name, flag)))
    ((blob, _),) = list(cad.StepNgeomStream(src))
    assert face_records(blob) == faces_of(name)
    cad.stream_ngeom_to_mesh([("solid", bytes(blob))], str(tmp_path / "out.stl"), "stl", **FINE)
    check(read_mesh(tmp_path / "out.stl"), name)
    mesh = cad.stream_step_to_meshes(src, **FINE)
    check(triangles(mesh.positions, mesh.indices), name)


# -- placed, mirrored, coloured --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["two", "mixed"])
@flags
def test_a_placed_solid(name, flag, tmp_path):
    s = Step()
    src = s.save(tmp_path / "in.stp", solid(s, name, flag), TURN)
    check(to_glb(src, tmp_path / "out.glb")[0], name, TURN)
    check(to_mesh(src, tmp_path / "out.stl"), name, TURN)
    cad.stream_step_to_step(str(src), str(tmp_path / "out.stp"), num_threads=1)
    found, faces, t = occt(tmp_path / "out.stp")
    assert (found, faces) == (pytest.approx(volume_of(name), rel=1e-6), faces_of(name))
    check(t, name, TURN)
    cad.stream_step_to_ifc(str(src), str(tmp_path / "out.ifc"), num_threads=1)
    ifc = tmp_path / "ifc.glb"
    cad.stream_ifc_to_glb(str(tmp_path / "out.ifc"), str(ifc), **FINE, num_threads=1, meshopt=False, model_scale=1.0)
    check(glb(ifc)[0], name, TURN)


@pytest.mark.parametrize("name", ["two", "mixed"])
@flags
def test_a_mirrored_solid(name, flag, tmp_path):
    """A STEP placement holds no mirror; the transform of a record does."""
    s, out = Step(), tmp_path / "out.stp"
    ((blob, _),) = list(cad.StepNgeomStream(str(s.save(tmp_path / "in.stp", solid(s, name, flag)))))
    stats = cad.stream_ngeom_to_step([("solid", bytes(blob), None, [MIRROR.T.ravel().tolist()])], str(out))
    assert (stats["faces_out"], stats["drop_reasons"]) == (faces_of(name), {})
    found, faces, t = occt(out)
    assert (found, faces) == (pytest.approx(volume_of(name), rel=1e-6), faces_of(name))
    check(t, name, MIRROR)
    check(to_mesh(out, tmp_path / "out.stl"), name, MIRROR)


@flags
def test_a_coloured_solid(flag, tmp_path):
    """The solid is red and one face of its cavity green: a turned face keeps its colour."""
    s = Step()
    item = solid(s, "one", flag)
    s.colour(item, (1, 0, 0))
    cavity = next(line for line in s.lines if "CLOSED_SHELL" in line)
    s.colour(int(cavity.split("(#")[1].split(",")[0]), (0, 1, 0))
    src = s.save(tmp_path / "in.stp", item)
    t, regions, colours = to_glb(src, tmp_path / "out.glb")
    assert sorted(colours) == [[0, 1, 0], [1, 0, 0]]
    assert regions == planes(t) == faces_of("one")
    check(t, "one")
    cad.stream_step_to_step(str(src), str(tmp_path / "out.stp"), num_threads=1)
    found, faces, t = occt(tmp_path / "out.stp")
    assert (found, faces) == (pytest.approx(volume_of("one"), rel=1e-6), faces_of("one"))
    check(t, "one")


# -- the rule itself -------------------------------------------------------------------------------------


@pytest.mark.parametrize("first", ["F", "T"])
def test_a_shell_used_twice(first, tmp_path):
    """Once as it is and once turned, in one item: the second use has its own faces."""
    s = Step()
    shell = s.shell(BOX[0])
    uses = [s.oriented(shell, flag) for flag in (first, "T" if first == "F" else "F")]
    src = s.save(tmp_path / "in.stp", s.add(f"SHELL_BASED_SURFACE_MODEL('',{refs(uses)})"))
    t, regions, _ = to_glb(src, tmp_path / "out.glb")
    assert regions == planes(t) == 12
    half = len(t) // 2
    signs = (1, -1) if first == "T" else (-1, 1)
    assert [volume(t[:half]), volume(t[half:])] == pytest.approx([4.0 * k for k in signs], abs=1e-4)
    blob, _ = cad.stream_step_to_ngeom(str(src))
    assert face_records(blob) == 12


@pytest.mark.parametrize("kind", ["CLOSED_SHELL", "OPEN_SHELL"])
def test_a_plain_shell_keeps_its_direction(kind, tmp_path):
    """Nothing turns a shell that looks inwards by itself, in a surface model or as the outer shell of a solid."""
    s = Step()
    shell = s.shell(BOX[0], inwards=True, kind=kind)
    item = (
        f"MANIFOLD_SOLID_BREP('',#{shell})" if kind == "CLOSED_SHELL" else f"SHELL_BASED_SURFACE_MODEL('',(#{shell}))"
    )
    t = to_mesh(s.save(tmp_path / "in.stp", s.add(item)), tmp_path / "out.stl")
    assert (volume(t), planes(t)) == (pytest.approx(-4.0, abs=1e-4), 6)


@flags
def test_an_oriented_outer_shell(flag, tmp_path):
    s = Step()
    shell = s.oriented(s.shell(BOX[0], inwards=flag == "F"), flag)
    src = s.save(tmp_path / "in.stp", s.add(f"MANIFOLD_SOLID_BREP('',#{shell})"))
    t = to_mesh(src, tmp_path / "out.stl")
    assert (volume(t), planes(t)) == (pytest.approx(4.0, abs=1e-4), 6)


@flags
def test_a_large_cavity_on_several_threads(flag, tmp_path):
    """A solid of over 2048 faces is read in slices of its faces, which may start and end within a cavity."""
    s = Step(poly=True)
    n = 20
    shell = s.shell(("box", (1, 1, 1), (3, 3, 3)), inwards=flag == "T", n=n)
    outer = s.shell(("box", (0, 0, 0), (SIDE,) * 3))
    item = s.add(f"BREP_WITH_VOIDS('solid',#{outer},(#{s.oriented(shell, flag)}))")
    src = s.save(tmp_path / "in.stp", item)
    for threads in (1, 4):
        out = tmp_path / f"{threads}.glb"
        cad.stream_step_to_glb(
            str(src), str(out), num_threads=threads, meshopt=False, model_scale=1.0, face_regions=True
        )
        t, regions, _ = glb(out)
        assert (volume(t), regions) == (pytest.approx(OUTER - 27, abs=1e-3), 6 + 6 * n * n)


def moved(shape, x, y, z):
    return cad.transform(shape, [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z])


@every
def test_a_file_written_by_occt(name, tmp_path):
    """OCCT writes the cavities that a boolean leaves with the flag .F."""
    shape = moved(cad.make_box(SIDE, SIDE, SIDE), SIDE / 2, SIDE / 2, SIDE / 2)
    for form, centre, _, _ in CAVITIES[name]:
        if form[0] == "box":
            tool = moved(cad.make_box(*map(float, form[2])), *centre)
        elif form[0] == "cylinder":
            tool = moved(cad.make_cylinder(form[2], form[3]), *form[1])
        else:
            tool = moved(cad.make_sphere(form[2]), *centre)
        shape = cad.boolean("DIFFERENCE", shape, tool)
    src = tmp_path / "in.stp"
    cad.write_step([shape], ["solid"], [(1, 0, 0)], str(src))
    assert "BREP_WITH_VOIDS" in src.read_text()
    t, regions, _ = to_glb(src, tmp_path / "out.glb")
    assert regions == faces_of(name) - CAVITIES[name].count(SPHERE)  # OCCT's sphere is one face
    check(t, name)
