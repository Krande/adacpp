"""The native pool's huge-root path (phase A) writes the serial path's geometry.

A root bigger than one thread's fair share is resolved and tessellated by face slices on every
thread, joined in face order and welded once (huge_root_tess.h). Its output must not depend on the
thread count: the same triangles and vertices per mesh as a 1-thread conversion, which takes no
phase A at all. The fixture is a generated faceted model -- one 2560-face sphere among six boxes --
in STEP and IFC (tests/fixtures/gen_faceted_fixtures.py).
"""

import importlib.util
import json
import pathlib
import struct
from collections import Counter

import numpy as np
import pytest
from test_round_faces import mesh_volume, read_triangles

import adacpp.cad

_GEN = pathlib.Path(__file__).parents[1] / "fixtures" / "gen_faceted_fixtures.py"
_spec = importlib.util.spec_from_file_location("gen_faceted_fixtures", _GEN)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def glb_meshes(path):
    """(name, triangles, vertices) per primitive, as a multiset, plus the totals."""
    b = path.read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20 : 20 + n])
    acc = g["accessors"]
    per = Counter()
    for m in g["meshes"]:
        for p in m["primitives"]:
            per[(m.get("name", ""), acc[p["indices"]]["count"] // 3, acc[p["attributes"]["POSITION"]]["count"])] += 1
    return per


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d = tmp_path_factory.mktemp("faceted")
    gen.write_step(d / "huge.stp")
    gen.write_ifc(d / "huge.ifc")
    return d


@pytest.mark.parametrize(
    "ext, convert", [("stp", adacpp.cad.stream_step_to_glb), ("ifc", adacpp.cad.stream_ifc_to_glb)]
)
def test_huge_root_threads_match_serial(models, tmp_path, ext, convert):
    src = str(models / f"huge.{ext}")
    serial, threaded = tmp_path / "t1.glb", tmp_path / "t4.glb"
    assert convert(src, str(serial), num_threads=1) == 7
    assert convert(src, str(threaded), num_threads=4) == 7
    one, four = glb_meshes(serial), glb_meshes(threaded)
    assert sum(k[1] * v for k, v in one.items()) >= 5000  # the sphere is there
    assert one == four


@pytest.mark.parametrize("rings", [0, 3], ids=["faceted", "with turned loops on tori"])
@pytest.mark.parametrize("mapped", [False, True], ids=["item", "mapped item"])
def test_a_cut_of_a_huge_solid_is_not_sliced(mapped, rings, tmp_path):
    """A slice has a part of the operand only. The whole product was missing with more than one thread."""
    volume, notes = {}, {}
    for cut in (False, True):
        gen.write_ifc(tmp_path / "model.ifc", rings=rings, cut=cut, mapped=mapped)
        for threads in (1, 2, 3):
            out = tmp_path / "model.glb"
            n = adacpp.cad.stream_ifc_to_glb(
                str(tmp_path / "model.ifc"), str(out), num_threads=threads, meshopt=False, deflection=0.0
            )
            assert n == 7
            report = adacpp.cad.last_stream_ifc_to_glb_report()
            assert report["dropped"] == report["incomplete"] == []
            volume[cut, threads], notes[cut, threads] = mesh_volume(*read_triangles(out)), report["shell_notes"]
    x, y = np.meshgrid(np.linspace(0.2, 0.4, 101), np.linspace(-0.1, 0.1, 101))
    bar = 0.04 * 2 * np.sqrt(1 - x**2 - y**2).mean()
    for threads in (1, 2, 3):
        # the faces of the sphere look inwards
        assert volume[True, threads] - volume[False, threads] == pytest.approx(bar, rel=0.02)
        assert volume[True, threads] == pytest.approx(volume[True, 1], rel=1e-5)
        assert notes[True, threads] == notes[False, threads] == ({"shell:loop-turned": 2 * rings} if rings else {})
