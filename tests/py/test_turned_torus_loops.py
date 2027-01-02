"""Faces of a torus whose loops run the wrong way round in the file.

The torus and the face beside it then use their common edge the same way. Read by the loops' sense alone the face is what
it should leave out, and the solid came out with 0 to 2 times its volume. OCCT writes a mirrored torus so."""

import re
from typing import ClassVar

import numpy as np
import pytest
from round_solids import Ifc, Step
from test_round_faces import (
    DEG,
    TRACKS,
    X,
    Y,
    Z,
    areas,
    beyond,
    cad,
    check,
    convert,
    cut,
    mesh_volume,
    open_edges,
    placed,
    read_triangles,
    rod,
    small_rods,
)

MAJOR, MINOR = 1.5, 0.5
TURNED, UNCLEAR = "shell:loop-turned", "shell:loop-unclear"


def nick(at):
    return placed(cad.make_sphere(0.2), Z, at)


def countersunk():
    return placed(cad.build_cone((0, 0, 0), (0, 0, 1), 0.3, 0.8), -Z, (MAJOR, 0, MINOR + 0.1))


CUTS = {
    "drilled upright": lambda: [rod(Z, (MAJOR, 0, 0), 0.2)],
    "drilled outward": lambda: [rod(X, (0, 0, 0), 0.2)],
    "nick on top": lambda: [nick((MAJOR, 0, MINOR))],
    "nick inside": lambda: [nick((MAJOR - MINOR, 0, 0))],
    "nick outside": lambda: [nick((MAJOR + MINOR, 0, 0))],
    "nick away from the seams": lambda: [nick((0, MAJOR, MINOR))],
    "drilled and nicked": lambda: [rod(Z, (MAJOR, 0, 0), 0.2), nick((-MAJOR, 0, MINOR))],
    "bored inside": lambda: [rod(Z, (0, 0, 0), 1.15)],
    "top cut off": lambda: [beyond(Z, (0, 0, 0.2))],
    "countersunk": lambda: [countersunk()],
    "bend, drilled": lambda: [beyond(X, (0, 0, 0)), rod(X, (-MAJOR, 0, 0), 0.2)],
}


def ring(name, mirror=False):
    return placed(cut(cad.build_torus((0, 0, 0), (0, 0, 1), MAJOR, MINOR), CUTS[name]()), Z, mirror=mirror)


def turn(path, *surfaces):
    """Turn every loop of the faces on these kinds of surfaces. Returns how many."""
    text = path.read_text()
    records = dict(re.findall(r"#(\d+)\s*=\s*([^;]*);", text))
    bounds = []
    for body in records.values():
        face = re.match(r"(?i:(?:IFC)?ADVANCED_?FACE)\s*\((?:'[^']*',)?\(([^)]*)\),#(\d+)", body)
        if face and re.sub("^IFC|_", "", records[face[2]].split("(")[0].strip().upper()) in surfaces:
            bounds += re.findall(r"#(\d+)", face[1])
    for b in bounds:
        body = records[b]
        other = re.sub(r"\.([TF])\.(\s*\)\s*)$", lambda m: f".{'F' if m[1] == 'T' else 'T'}.{m[2]}", body)
        assert other != body
        text = re.sub(rf"#{b}\s*=\s*{re.escape(body)};", lambda _, b=b, other=other: f"#{b}={other};", text)
    path.write_text(text)
    return len(bounds)


class SharedEdges(Ifc):
    """The closed shell of a STEP file record by record, so that its faces share their edges. Ours doesn't write it so."""

    NAMES: ClassVar = {
        **Ifc.NAMES,
        "LINE": "IFCLINE",
        "VECTOR": "IFCVECTOR",
        "B_SPLINE_CURVE_WITH_KNOTS": "IFCBSPLINECURVEWITHKNOTS",
        "CLOSED_SHELL": "IFCCLOSEDSHELL",
    }

    def __init__(self, text):
        super().__init__()
        self.source = dict(re.findall(r"#(\d+)\s*=\s*([^;]*);", re.sub(r"\s*\n\s*", "", text)))
        self.made = {}

    def copy(self, ref):
        if ref not in self.made:
            kind, body = re.match(r"(\w+)\('[^']*',(.*)\)$", self.source[ref]).groups()
            if kind in ("SURFACE_CURVE", "SEAM_CURVE"):
                self.made[ref] = self.copy(re.match(r"#(\d+)", body)[1])
            else:
                body = re.sub(r"#(\d+)", lambda m: self.copy(m[1]), body)
                self.made[ref] = self.add(self.name(kind, body))
        return self.made[ref]

    def faces(self):
        (shell,) = (body for body in self.source.values() if body.startswith("CLOSED_SHELL"))
        return [self.copy(ref) for ref in re.findall(r"#(\d+)", shell)]


def file_of(solid, kind, tmp_path):
    """`solid` in a file, with its faces as OCCT writes them in STEP."""
    source = tmp_path / "ring.step"
    cad.write_step([solid], ["solid"], [(0.5, 0.5, 0.5)], str(source))
    if kind == "ifc":
        f = SharedEdges(source.read_text())
        source = tmp_path / "ring.ifc"
        f.write(source, f.faces())
    return source


def kinds(name):
    """IFC has no surface for a cone."""
    return ["step"] if name == "countersunk" else ["step", "ifc"]


def notes(source, tmp_path):
    """What the writer that reads this kind of file says of loops. The STEP writer has notes on shells of its own."""
    if source.suffix == ".ifc":
        told = cad.stream_ifc_to_step(str(source), str(tmp_path / "noted.step"))["shell_notes"]
    else:
        told = cad.stream_step_to_ifc(str(source), str(tmp_path / "noted.ifc"))["shell_notes"]
    return {what: n for what, n in told.items() if what.startswith("shell:loop")}


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("mirror", [False, True], ids=["as built", "mirrored"])
@pytest.mark.parametrize("name", CUTS)
def test_cut_ring(name, mirror, track, tmp_path):
    solid = ring(name, mirror)
    points, triangles, _ = convert(file_of(solid, "step", tmp_path), tmp_path / "ring.glb", track)
    assert mesh_volume(points, triangles) == pytest.approx(cad.volume(solid), rel=0.03)
    if track == "cdt" and name != "countersunk":
        assert open_edges(points, triangles) == 0


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("name, kind", [(name, kind) for name in CUTS for kind in kinds(name)])
def test_turned_loops_are_repaired_and_told(name, kind, track, tmp_path):
    source = file_of(ring(name), kind, tmp_path)
    right = convert(source, tmp_path / "right.glb", track)
    assert notes(source, tmp_path) == {}
    assert turn(source, "TOROIDALSURFACE")
    points, triangles, _ = convert(source, tmp_path / "ring.glb", track)
    assert mesh_volume(points, triangles) == pytest.approx(mesh_volume(*right[:2]), rel=1e-3)
    told = notes(source, tmp_path)
    assert told.pop(TURNED) >= 1 and told == {}


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize(
    "name, surface, kind",
    [
        (name, surface, kind)
        for name, surface in (
            ("drilled upright", "CYLINDRICALSURFACE"),
            ("bored inside", "CYLINDRICALSURFACE"),
            ("countersunk", "CONICALSURFACE"),
            ("nick on top", "SPHERICALSURFACE"),
            ("nick away from the seams", "SPHERICALSURFACE"),
            ("top cut off", "PLANE"),
        )
        for kind in kinds(name)
    ],
)
def test_right_torus_beside_a_turned_loop(name, surface, kind, track, tmp_path):
    """The neighbour is wrong: the torus stays as it is, and that they contradict each other is told."""
    source = file_of(ring(name), kind, tmp_path)
    right = convert(source, tmp_path / "right.glb", track)
    assert turn(source, surface)
    mesh = convert(source, tmp_path / "ring.glb", track)
    told = notes(source, tmp_path)
    assert told.pop(UNCLEAR) >= 1 and told == {}
    each = [np.bincount(m[2], weights=areas(*m[:2])) for m in (right, mesh)]
    torus = int(np.argmax(each[0]))  # the largest face
    assert each[1][torus] == pytest.approx(each[0][torus], rel=1e-3)
    if surface in ("PLANE", "CONICALSURFACE"):  # the loop of a cylinder or a ball harms its own face, as it did
        assert mesh_volume(*mesh[:2]) == pytest.approx(mesh_volume(*right[:2]), rel=1e-3)


@pytest.mark.parametrize("kind", ["step", "ifc"])
def test_nothing_tells(kind, tmp_path):
    """A ball joined to a ring across a seam: with the other parts of the two faces it would be what they have in common, a solid as
    well. So nothing tells which loop is wrong. It is counted, and stays as it is."""
    solid = cad.boolean("UNION", cad.build_torus((0, 0, 0), (0, 0, 1), MAJOR, MINOR), nick((MAJOR, 0, MINOR)))
    source = file_of(solid, kind, tmp_path)
    assert notes(source, tmp_path) == {}
    assert turn(source, "TOROIDALSURFACE")
    assert notes(source, tmp_path) == {UNCLEAR: 1}


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("kind", ["step", "ifc"])
def test_seams_tell(kind, track, tmp_path):
    """The same away from the seams: the torus has a bound of them, so that the other one is a hole."""
    solid = cad.boolean("UNION", cad.build_torus((0, 0, 0), (0, 0, 1), MAJOR, MINOR), nick((0, MAJOR, MINOR)))
    source = file_of(solid, kind, tmp_path)
    right = mesh_volume(*convert(source, tmp_path / "right.glb", track)[:2])
    assert turn(source, "TOROIDALSURFACE") == 2
    assert mesh_volume(*convert(source, tmp_path / "ring.glb", track)[:2]) == pytest.approx(right, rel=1e-3)
    assert notes(source, tmp_path) == {TURNED: 2}


def flat_ring(f, at, h=0.2, plane=(False, False), torus=(False, False)):
    """A ring cut off flat at a height: the faces on the plane and the torus, and the exact volume and areas. `plane` and
    `torus`: whether the outer and the inner circle run the wrong way round there."""
    wide = np.sqrt(MINOR**2 - h * h)
    outer, inner, top = MAJOR + wide, MAJOR - wide, np.asarray(at, float) + Z * h
    faces = [
        f.face(f.surface("PLANE", top, Z), [(top, Z, outer, not plane[0]), (top, Z, inner, plane[1])]),
        f.face(
            f.surface("TOROIDAL_SURFACE", at, Z, MAJOR, MINOR),
            [(top, Z, outer, torus[0]), (top, Z, inner, not torus[1])],
        ),
    ]
    section = MINOR**2 * np.arccos(-h / MINOR) + h * wide
    surfaces = [np.pi * (outer**2 - inner**2), 2 * np.pi * MAJOR * MINOR * (np.pi + 2 * np.arcsin(h / MINOR))]
    return faces, 2 * np.pi * MAJOR * section, surfaces


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("kind", [Step, Ifc])
@pytest.mark.parametrize("plane_turned", [False, True], ids=["right plane", "turned plane"])
@pytest.mark.parametrize("turned", ["none", "one", "both"])
def test_loops_by_themselves(turned, plane_turned, kind, track, tmp_path):
    """Two circles on the torus, each the right or the wrong way round, and so those on the plane, which was meshed right
    either way."""
    f = kind()
    faces, volume, exact = flat_ring(f, (0, 0, 0), plane=[plane_turned] * 2, torus=(turned != "none", turned == "both"))
    source = tmp_path / f"ring.{kind.__name__.lower()}"
    f.write(source, faces)
    mesh = convert(source, tmp_path / "ring.glb", track, DEG)
    check(mesh, volume, exact, scale=1000.0)
    assert open_edges(*mesh[:2]) == 0
    told = {TURNED: ["none", "one", "both"].index(turned), UNCLEAR: 2 * plane_turned}
    assert notes(source, tmp_path) == {what: n for what, n in told.items() if n}


SEAMS = {  # the seams of a torus are its largest circle and the section at y = 0, x > 0
    "drilled": lambda: [rod(Z, (0, MAJOR, 0), 0.2)],
    "nicked": lambda: [nick((-0.5 * MAJOR, 0.9 * MAJOR, 0.9 * MINOR))],
    "drilled twice, once across a seam": lambda: [rod(Z, (0, MAJOR, 0), 0.2), rod(Z, (MAJOR, 0, 0), 0.15)],
}


def seam_bound_last(path):
    """Put the bound of a torus that is made of its seams behind the others. Returns how many edges it has."""
    text = re.sub(r"\s*\n\s*", "", path.read_text()).replace(";", ";\n")
    records = dict(re.findall(r"#(\d+)\s*=\s*([^;]*);", text))
    for body in records.values():
        face = re.match(r"(?i:(?:IFC)?ADVANCED_?FACE)\s*\((?:'[^']*',)?\(([^)]*)\),#(\d+)", body)
        if not face or "TORO" not in records[face[2]].upper():
            continue
        bounds = face[1].split(",")
        for b in bounds:
            loop = re.search(r"#(\d+),\.[TF]\.", records[b[1:]])[1]
            edges = [re.search(r"#(\d+),\.[TF]\.", records[e])[1] for e in re.findall(r"#(\d+)", records[loop])]
            if all(edges.count(e) == 2 for e in edges):
                others = [x for x in bounds if x != b]
                path.write_text(text.replace(body, body.replace(face[1], ",".join([*others, b]))))
                return len(edges)
    return 0


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("last", [False, True], ids=["as written", "seams last"])
@pytest.mark.parametrize("kind", ["step", "ifc"])
@pytest.mark.parametrize("name", SEAMS)
def test_bound_of_seams(name, kind, last, track, tmp_path):
    """A hole that touches no seam leaves the torus a bound of its seams only. OCCT writes that of a mirrored one the
    wrong way round, where all edges that the torus shares can fit."""
    for mirror in (False, True):
        solid = cut(cad.build_torus((0, 0, 0), (0, 0, 1), MAJOR, MINOR), SEAMS[name]())
        solid = placed(solid, (0.2, -0.5, 0.8), (3.0, -2.0, 1.0), mirror)
        source = file_of(solid, kind, tmp_path)
        if last and not seam_bound_last(source):
            assert "across" in name  # the hole across a seam has made one line of them
            return
        points, triangles, _ = convert(source, tmp_path / "ring.glb", track, DEG)
        scale = 1e-9 if kind == "ifc" else 1.0
        # cdt leaves a few edges open if the outermost bound isn't the first, mirrored or not
        assert mesh_volume(points, triangles) == pytest.approx(cad.volume(solid) * scale, rel=0.04 if last else 0.03)
        told = notes(source, tmp_path)
        assert UNCLEAR not in told and (TURNED in told) == mirror


def test_bound_of_seams_in_an_open_shell(tmp_path):
    """The face tells it by itself, so that it doesn't matter what it is a part of."""
    solid = cut(cad.build_torus((0, 0, 0), (0, 0, 1), MAJOR, MINOR), SEAMS["drilled"]())
    source = file_of(placed(solid, (0.2, -0.5, 0.8), (3.0, -2.0, 1.0), mirror=True), "step", tmp_path)
    text, n = re.subn(
        r"MANIFOLD_SOLID_BREP\('([^']*)',(#\d+)\)", r"SHELL_BASED_SURFACE_MODEL('\1',(\2))", source.read_text()
    )
    assert n == 1
    source.write_text(text.replace("CLOSED_SHELL", "OPEN_SHELL"))
    points, triangles, _ = convert(source, tmp_path / "ring.glb")
    assert abs(mesh_volume(points, triangles)) == pytest.approx(cad.volume(solid), rel=0.03)
    assert notes(source, tmp_path) == {TURNED: 1}


def test_mirrored_ring_without_neighbours(tmp_path):
    """Its loops are seams only, and nothing says which way round they run: it stays as it was."""
    solid = cad.build_torus((0, 0, 0), (0, 0, 1), MAJOR, MINOR)
    cad.write_step([placed(solid, Y, mirror=True)], ["solid"], [(0.5, 0.5, 0.5)], str(tmp_path / "ring.step"))
    points, triangles, _ = convert(tmp_path / "ring.step", tmp_path / "ring.glb")
    assert mesh_volume(points, triangles) == pytest.approx(cad.volume(solid), rel=0.03)


def told_on_stderr(capfd):
    """The counts of the line that the browser and the command line show as well."""
    lines = [line for line in capfd.readouterr().err.splitlines() if line.startswith("[SHELL-LOOPS]")]
    return [tuple(int(n) for n in re.findall(r"(\d+) shell:", line)) for line in lines]


# From 2048 faces on a solid is meshed in slices if it is a thread's share of the file. `together`: each torus beside its
# plane, or else all tori first and their planes last, so that no slice has both.
@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize("kind", [Step, Ifc])
def test_in_slices(kind, together, track, tmp_path, capfd):
    f = kind()
    rings = [flat_ring(f, (0, 0, 5 * i), torus=(i % 3 != 0, i % 3 == 2)) for i in range(7)]
    rods, volume, exact = small_rods(f, 700)
    planes, tori = zip(*(r[0] for r in rings))
    faces = [*tori, *rods, *planes]
    if together:
        faces = [x for i, r in enumerate(rings) for x in r[0] + rods[300 * i : 300 * (i + 1)]]
    volume += sum(r[1] for r in rings)
    surface = sum(exact) + sum(sum(r[2]) for r in rings)
    source = tmp_path / f"rings.{kind.__name__.lower()}"
    # a second body, as an IFC file with one product is not sliced
    if kind is Step:
        f.by, f.edges = np.array((0.0, 0.0, 200.0)), {}
        f.write(source, faces, small_rods(f, 2)[0])
    else:
        f.write(source, faces)
        text = source.read_text()
        proxy = re.search(r"#\d+=(IFCBUILDINGELEMENTPROXY\('0000000000000000000002'.*?\);)", text, re.DOTALL)[1]
        records = len(f.lines)
        box = [
            f"#{records + 1}=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,1.,1.);",
            f"#{records + 2}=IFCDIRECTION((0.,0.,1.));",
            f"#{records + 3}=IFCEXTRUDEDAREASOLID(#{records + 1},$,#{records + 2},1.);",
            f"#{records + 4}=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#{records + 3}));",
            f"#{records + 5}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{records + 4}));",
            f"#{records + 6}=IFCBUILDINGELEMENTPROXY('0000000000000000000003',$,'box',$,$,$,#{records + 5},$,$);",
        ]
        source.write_text(text.replace(proxy, proxy + "\n" + "\n".join(box)))
    volume += small_rods(Step(), 2)[1] if kind is Step else 1.0
    surface += sum(small_rods(Step(), 2)[2]) if kind is Step else 6.0
    convert_it = cad.stream_step_to_glb if kind is Step else cad.stream_ifc_to_glb
    meshes = []
    for threads in (1, 2, 3):
        target = tmp_path / f"{threads}.glb"
        capfd.readouterr()
        convert_it(
            str(source),
            str(target),
            angular_deg=DEG,
            num_threads=threads,
            meshopt=False,
            pipeline=track,
            deflection=0.0,
        )
        assert told_on_stderr(capfd) == [(6, 0)]
        if kind is Ifc:
            assert cad.last_stream_ifc_to_glb_report()["shell_notes"] == {TURNED: 6}
        points, triangles = read_triangles(target)
        assert mesh_volume(points, triangles) * 1e9 == pytest.approx(volume, rel=0.03)
        assert areas(points, triangles).sum() * 1e6 == pytest.approx(surface, rel=0.03)
        corner = points[triangles].reshape(-1, 9)
        meshes.append(corner[np.lexsort(corner.T)])
    assert np.array_equal(meshes[0], meshes[1]) and np.array_equal(meshes[0], meshes[2])


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("name", ["nick away from the seams", "nick inside"])
def test_nick_in_slices(name, track, tmp_path, capfd):
    """A ring and the ball that nicked it, in one face or in two, as far apart in the shell as can be."""
    source = file_of(ring(name), "step", tmp_path)
    volume = cad.volume(ring(name))
    assert turn(source, "TOROIDALSURFACE")
    text = source.read_text()
    extra = Step()
    extra.by = np.array((0.0, 0.0, 50.0))
    rods, rods_volume, _ = small_rods(extra, 800)
    top = max(map(int, re.findall(r"#(\d+)\s*=", text)))
    records = [
        f"#{top + i + 1}=" + re.sub(r"#(\d+)", lambda m: f"#{top + int(m[1])}", body) + ";"
        for i, body in enumerate(extra.lines)
    ]
    of = ",".join(f"#{top + int(r[1:])}" for r in rods)
    text, n = re.subn(r"(CLOSED_SHELL\('[^']*',\(#\d+),", lambda m: f"{m[1]},{of},", text)
    assert n == 1
    head, tail = text.rsplit("ENDSEC;", 1)
    source.write_text(head + "\n".join(records) + "\nENDSEC;" + tail)
    meshes, counts = [], []
    for threads in (1, 3):
        capfd.readouterr()
        cad.stream_step_to_glb(
            str(source), str(tmp_path / "out.glb"), angular_deg=DEG, num_threads=threads, meshopt=False, pipeline=track
        )
        ((turned, unclear),) = told_on_stderr(capfd)
        assert turned >= 1 and unclear == 0
        counts.append(turned)
        points, triangles = read_triangles(tmp_path / "out.glb")
        scale = np.ptp(points[:, 0]) / 190  # from the ring to the last rod, in the file's unit
        assert mesh_volume(points, triangles) == pytest.approx((volume + rods_volume) * scale**3, rel=0.03)
        corner = points[triangles].reshape(-1, 9)
        meshes.append(corner[np.lexsort(corner.T)])
    assert np.array_equal(*meshes) and counts[0] == counts[1]


def test_every_conversion_tells(tmp_path, capfd):
    f = Step()
    f.write(tmp_path / "ring.step", flat_ring(f, (0, 0, 0), torus=(True, False))[0])
    f = Ifc()
    f.write(tmp_path / "ring.ifc", flat_ring(f, (0, 0, 0), torus=(True, False))[0])
    step, ifc, out = str(tmp_path / "ring.step"), str(tmp_path / "ring.ifc"), str(tmp_path / "out")
    told = {TURNED: 1}
    assert cad.stream_step_to_step(step, out)["shell_notes"] == told
    assert cad.stream_ifc_to_step(ifc, out)["shell_notes"] == told
    for threads in (1, 2):
        assert cad.stream_step_to_ifc(step, out, num_threads=threads)["shell_notes"] == told
    parity = cad.step_parity(step)
    assert parity["step"]["shell_notes"] == parity["ifc"]["shell_notes"] == told
    capfd.readouterr()
    for run in (
        lambda: cad.stream_step_to_glb(step, out),
        lambda: cad.stream_ifc_to_glb(ifc, out),
        lambda: cad.stream_step_to_mesh(step, out, "stl"),
        lambda: cad.stream_step_to_meshes(step),
        lambda: cad.stream_step_to_ngeom(step),
        lambda: list(cad.StepNgeomStream(step)),
        lambda: list(cad.IfcNgeomStream(ifc)),
    ):
        run()
        assert told_on_stderr(capfd) == [(1, 0)]
    assert cad.last_stream_ifc_to_glb_report()["shell_notes"] == told
    for stream in (cad.StepNgeomStream(step), cad.IfcNgeomStream(ifc)):
        records = [blob for blob, _ in stream]
        assert stream.shell_notes == told and len(records) == 1


def test_copies_of_a_shell_keep_their_own_edges(tmp_path):
    """Two mapped copies of a shell in one body have the same records for their edges, and are no less apart."""
    f = Ifc()
    f.write(tmp_path / "ring.ifc", flat_ring(f, (0, 0, 0))[0])
    text = (tmp_path / "ring.ifc").read_text()
    n = len(f.lines)
    shape = re.search(r"#(\d+)=IFCSHAPEREPRESENTATION", text)[1]
    origin = re.search(r"IFCLOCALPLACEMENT\(\$,#(\d+)\)", text)[1]
    more = [f"#{n + 1}=IFCREPRESENTATIONMAP(#{origin},#{shape});"]
    for i in (0, 1):
        k = n + 2 + 3 * i
        more += [
            f"#{k}=IFCCARTESIANPOINT(({10 * i}.,0.,0.));",
            f"#{k + 1}=IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#{k},1.,$);",
            f"#{k + 2}=IFCMAPPEDITEM(#{n + 1},#{k + 1});",
        ]
    more.append(f"#{n + 8}=IFCSHAPEREPRESENTATION($,'Body','MappedRepresentation',(#{n + 4},#{n + 7}));")
    text = text.replace(f"IFCPRODUCTDEFINITIONSHAPE($,$,(#{shape}))", f"IFCPRODUCTDEFINITIONSHAPE($,$,(#{n + 8}))")
    head, tail = text.rsplit("ENDSEC;", 1)
    (tmp_path / "two.ifc").write_text(head + "\n".join(more) + "\nENDSEC;" + tail)
    stats = cad.stream_ifc_to_step(str(tmp_path / "two.ifc"), str(tmp_path / "two.step"))
    assert stats["shell_notes"] == {}
    points = re.findall(r"CARTESIAN_POINT\('',\(([^)]*)\)", (tmp_path / "two.step").read_text())
    assert np.ptp([[float(x) for x in p.split(",")] for p in points], axis=0).max() > 10


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("kind", [Step, Ifc])
def test_operand_of_a_cut(kind, track, tmp_path, capfd):
    """Half of a ring is cut away by a block."""
    f = kind()
    faces, volume, _ = flat_ring(f, (0, 0, 0), torus=(True, True))
    source = tmp_path / f"ring.{kind.__name__.lower()}"
    f.write(source, faces)
    text = source.read_text()
    prefix, name = ("", "'',") if kind is Step else ("IFC", "")
    n = len(f.lines)
    solid = re.search(r"#(\d+)=(MANIFOLD_SOLID_BREP|IFCADVANCEDBREP)", text)[1]
    corners = [(0, -4), (4, -4), (4, 4), (0, 4)]
    more = [f"{prefix}CARTESIAN{'_' * (not prefix)}POINT({name}({x}.,{y}.))" for x, y in corners]
    more.append(f"{prefix}POLYLINE({name}({','.join(f'#{n + i}' for i in (1, 2, 3, 4, 1))}))")
    if kind is Step:
        more += [
            f"ARBITRARY_CLOSED_PROFILE_DEF(.AREA.,'',#{n + 5})",
            "CARTESIAN_POINT('',(0.,0.,-2.))",
            "DIRECTION('',(0.,0.,1.))",
            "DIRECTION('',(1.,0.,0.))",
            f"AXIS2_PLACEMENT_3D('',#{n + 7},#{n + 8},#{n + 9})",
            f"EXTRUDED_AREA_SOLID('',#{n + 6},#{n + 10},#{n + 8},4.)",
            f"BOOLEAN_RESULT('',.DIFFERENCE.,#{solid},#{n + 11})",
        ]
    else:
        more += [
            f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{n + 5})",
            "IFCCARTESIANPOINT((0.,0.,-2.))",
            "IFCDIRECTION((0.,0.,1.))",
            "IFCDIRECTION((1.,0.,0.))",
            f"IFCAXIS2PLACEMENT3D(#{n + 7},#{n + 8},#{n + 9})",
            f"IFCEXTRUDEDAREASOLID(#{n + 6},#{n + 10},#{n + 8},4.)",
            f"IFCBOOLEANRESULT(.DIFFERENCE.,#{solid},#{n + 11})",
        ]
    text, count = re.subn(rf"(SHAPE_?REPRESENTATION\([^\n]*)\(#{solid}\)", rf"\1(#{n + 12})", text)
    assert count == 1
    head, tail = text.rsplit("ENDSEC;", 1)
    records = "".join(f"#{n + 1 + i}={body};\n" for i, body in enumerate(more))
    source.write_text(head + records + "ENDSEC;" + tail)
    capfd.readouterr()
    to_glb = cad.stream_step_to_glb if kind is Step else cad.stream_ifc_to_glb
    to_glb(str(source), str(tmp_path / "ring.glb"), angular_deg=DEG, meshopt=False, pipeline=track, deflection=0.0)
    points, triangles = read_triangles(tmp_path / "ring.glb")
    assert told_on_stderr(capfd) == [(2, 0)]
    assert mesh_volume(points, triangles) * 1e9 == pytest.approx(volume / 2, rel=0.03)


@pytest.mark.parametrize("track", TRACKS)
def test_cavity(track, tmp_path, capfd):
    """A ring is left out of a cylinder."""
    f = Step()
    (flat, torus), volume, _ = flat_ring(f, (0, 0, 0), torus=(True, True))
    low, high = np.array((0.0, 0.0, -2.0)), np.array((0.0, 0.0, 2.0))
    outer = [
        f.face(f.surface("PLANE", low, -Z), [(low, Z, 3.0, False)]),
        f.face(f.surface("PLANE", high, Z), [(high, Z, 3.0, True)]),
        f.face(f.surface("CYLINDRICAL_SURFACE", low, Z, 3.0), [(low, Z, 3.0, True), (high, Z, 3.0, False)]),
    ]
    inner = f.add(f"CLOSED_SHELL('',({flat},{torus}))")
    cavity = f.add(f"ORIENTED_CLOSED_SHELL('',*,{inner},.F.)")
    f.write(tmp_path / "ring.step", outer)
    text, count = re.subn(
        r"MANIFOLD_SOLID_BREP\('solid',(#\d+)\)",
        rf"BREP_WITH_VOIDS('solid',\1,({cavity}))",
        (tmp_path / "ring.step").read_text(),
    )
    assert count == 1
    (tmp_path / "ring.step").write_text(text)
    capfd.readouterr()
    points, triangles, _ = convert(tmp_path / "ring.step", tmp_path / "ring.glb", track, DEG)
    assert told_on_stderr(capfd) == [(2, 0)]
    assert mesh_volume(points, triangles) * 1e9 == pytest.approx(36 * np.pi - volume, rel=0.01)
