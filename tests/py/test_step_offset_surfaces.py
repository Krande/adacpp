"""Faces of a STEP file on an OFFSET_SURFACE of a plane, cylinder, cone, sphere or torus: a surface of the same kind.

OCCT writes a solid, and its surfaces are written again as offsets of others, larger or smaller by the distance.
"""

import math
import re

import pytest
from test_step_edge_curves import in_occ, measured, triangles

from adacpp import cad


def zone(ball):
    """Without the poles, which OCCT loses on an offset sphere."""
    for z, up in ((3.5, True), (2.5, False)):
        ball = cad.boolean("INTERSECTION", ball, cad.make_halfspace((1.0, 2.0, z), (0.0, 0.0, 1.0), up))
    return ball


SOLIDS = {
    "PLANE": lambda: cad.build_box((1.0, 2.0, 3.0), (0.6, 0.0, 0.8), (0.8, 0.0, -0.6), 2.0, 3.0, 4.0),
    "CYLINDRICAL_SURFACE": lambda: cad.build_cylinder((1.0, 2.0, 3.0), (0.6, 0.0, 0.8), 1.0, 2.0),
    "CONICAL_SURFACE": lambda: cad.build_cone((1.0, 2.0, 3.0), (0.6, 0.0, 0.8), 1.0, 2.0),
    "SPHERICAL_SURFACE": lambda: zone(cad.build_sphere((1.0, 2.0, 3.0), 1.0)),
    "TOROIDAL_SURFACE": lambda: cad.build_torus((1.0, 2.0, 3.0), (0.6, 0.0, 0.8), 3.0, 1.0),
}
WAYS = {
    "offset": "#{n}=OFFSET_SURFACE('',#{basis},{d!r},.F.);",
    "offset of trimmed": "#{n}=OFFSET_SURFACE('',#{k},{d!r},.F.);#{k}=RECTANGULAR_TRIMMED_SURFACE('',#{basis},0.,1.,0.,1.,.T.,.T.);",
    "trimmed of offset": "#{n}=RECTANGULAR_TRIMMED_SURFACE('',#{k},0.,1.,0.,1.,.T.,.T.);#{k}=OFFSET_SURFACE('',#{basis},{d!r},.F.);",
    "offset of offset": "#{n}=OFFSET_SURFACE('',#{k},{half!r},.F.);#{k}=OFFSET_SURFACE('',#{basis},{half!r},.F.);",
    # the trimmed one's normal is the other way, so the distance is, too
    "offset of turned": "#{n}=OFFSET_SURFACE('',#{k},{back!r},.F.);#{k}=RECTANGULAR_TRIMMED_SURFACE('',#{basis},0.,1.,0.,1.,.F.,.T.);",
    "turned of offset": "#{n}=RECTANGULAR_TRIMMED_SURFACE('',#{k},0.,1.,0.,1.,.T.,.F.);#{k}=OFFSET_SURFACE('',#{basis},{d!r},.F.);",
}


def offsets(text, kind, d, way="offset", down=0.0):
    """The file with each surface of `kind` as an offset by `d`. `down`: how far a cone's own placement is moved."""
    text = re.sub(r"\s*\n\s*", " ", text)
    number = max(int(i) for i in re.findall(r"#(\d+) ?=", text))
    points = {
        int(i): eval(p) for i, p in re.findall(r"#(\d+) ?= ?(?:CARTESIAN_POINT|DIRECTION)\('',(\([^()]*\))\)", text)
    }
    added, changed = [], 0

    def instead(found):
        nonlocal number, changed
        n, axis, rest = int(found[1]), int(found[2]), [float(x) for x in found[3].split(",") if x.strip()]
        at, z, x = map(int, re.search(rf"#{axis} ?= ?AXIS2_PLACEMENT_3D\('',#(\d+),#(\d+),#(\d+)\)", text).groups())
        along = 0.0
        if kind == "PLANE":
            along = -d
        elif kind == "CONICAL_SURFACE":
            along = down
            rest[0] += down * math.tan(rest[1]) - d / math.cos(rest[1])
        else:
            rest[-1] -= d
        assert all(r >= 0 for r in rest)
        p = tuple(a + along * b for a, b in zip(points[at], points[z]))
        basis, k = number + 3, number + 4
        sizes = "".join(f",{r!r}" for r in rest)
        added.append(
            f"#{number + 1}=CARTESIAN_POINT('',{p!r});#{number + 2}=AXIS2_PLACEMENT_3D('',#{number + 1},#{z},#{x});"
            f"#{basis}={kind}('',#{number + 2}{sizes});"
        )
        number += 4
        changed += 1
        if "turned" in way:  # and the face says that it is against the surface
            turned.add(n)
        return WAYS[way].format(n=n, basis=basis, k=k, d=d, half=d / 2, back=-d)

    turned = set()
    out = re.sub(rf"#(\d+) ?= ?{kind}\('',#(\d+)((?:,[^(),]+)*)\) ?;", instead, text)
    for n in turned:
        out = re.sub(rf"(ADVANCED_FACE\('',\([^()]*\),#{n},\.)([TF])", lambda f: f[1] + "TF"[f[2] == "T"], out)
    assert changed
    head, tail = out.rsplit("ENDSEC;", 1)
    return f"{head}{''.join(added)}ENDSEC;{tail}"


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    def write(kind):
        path = tmp_path_factory.mktemp("solids") / "a.stp"
        shape = SOLIDS[kind]()
        cad.write_step([shape], ["a"], [(0.5, 0.5, 0.5)], str(path))
        return path.read_text(), cad.volume(shape)

    return {kind: write(kind) for kind in SOLIDS}


def check(src, tmp_path, volume):
    assert measured(triangles(src, 2.0))[0] == pytest.approx(volume, rel=3e-3)
    step, ifc, back = tmp_path / "out.stp", tmp_path / "out.ifc", tmp_path / "back.stp"
    assert cad.stream_step_to_step(str(src), str(step))["drop_reasons"] == {}
    assert "OFFSET_SURFACE" not in step.read_text()
    assert in_occ(step) == pytest.approx(volume, rel=1e-5)
    assert cad.stream_step_to_ifc(str(src), str(ifc))["drop_reasons"] == {}
    assert cad.stream_ifc_to_step(str(ifc), str(back))["drop_reasons"] == {}
    assert in_occ(back) == pytest.approx(volume, rel=1e-5)


@pytest.mark.parametrize("d", [0.25, -0.25])
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("kind", SOLIDS)
def test_an_offset_is_a_surface_of_the_same_kind(kind, way, d, written, tmp_path):
    text, volume = written[kind]
    src = tmp_path / "in.stp"
    src.write_text(offsets(text, kind, d, way))
    if way in ("offset", "offset of offset"):  # OCCT takes the ends of a trimmed one for those of the face
        found = in_occ(src)  # it turns a face on an offset sphere inside out
        assert (abs(found) if kind == "SPHERICAL_SURFACE" else found) == pytest.approx(volume, rel=1e-5)
    check(src, tmp_path, volume)


@pytest.mark.parametrize("down", [-3.0, -4.0])
def test_the_tip_of_a_cone_passes_its_placement(down, written, tmp_path):
    """The tip is at -2 on the axis: at the basis's placement the radius of the offset would be negative."""
    text, volume = written["CONICAL_SURFACE"]
    src = tmp_path / "in.stp"
    src.write_text(offsets(text, "CONICAL_SURFACE", -1.0, down=down))
    check(src, tmp_path, volume)


@pytest.mark.parametrize("kind", ["CYLINDRICAL_SURFACE", "SPHERICAL_SURFACE", "TOROIDAL_SURFACE"])
def test_an_offset_to_nothing_is_left_out(kind, written, tmp_path):
    text, _ = written[kind]
    src = tmp_path / "in.stp"
    text = offsets(text, kind, -0.5)
    src.write_text(text.replace(",-0.5,.F.)", ",-1.5,.F.)"))  # of a radius of 1.5
    for convert, out in ((cad.stream_step_to_step, "a.stp"), (cad.stream_step_to_ifc, "a.ifc")):
        stats = convert(str(src), str(tmp_path / out))
        assert stats["drop_reasons"] == {"surface:OFFSET_SURFACE-without-a-radius": 1}
