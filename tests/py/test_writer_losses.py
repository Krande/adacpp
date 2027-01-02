"""What is missing in a written STEP or IFC file is told alike by cad.stream_ifc_to_step and cad.stream_step_to_ifc, the
program `adacpp` and the browser's module.

The program and the browser's module said nothing of it. Now both name it on stderr, with the numbers and the names that
the dict of the Python function has. The browser's module is held to the same files in tools/test_brep_writer_wasm.mjs.
"""

import json
import pathlib
import re
import shutil
import subprocess

import pytest
from test_ifc_to_step_forms import BLUE, RED
from test_ifc_to_step_forms import Model as IfcModel
from test_step_to_step_structure import Model as StepModel

from adacpp import cad

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "brep_writer"
PROGRAM = shutil.which("adacpp")
KINDS = {
    "drop_reasons": "[BREP-DROPPED]",
    "not_kept": "[BREP-NOT-KEPT]",
    "edges_straightened": "[EDGES-STRAIGHTENED]",
}


def other_lines(path, curves):
    """Put the curves in the place of the first lines."""
    text = path.read_text()
    for curve in curves:
        text = re.sub(r"=(IFC)?LINE\(.*\);", f"={curve};", text, count=1)
    path.write_text(text)


def losses(folder):
    """losses.ifc: a sweep along no way, and a product with two colours. losses.step: a face without an outline.
    straight.ifc, straight.step: an edge on a curve that isn't read, and one on a spline without control points."""
    m = IfcModel()
    m.part("two colours", *[m.paint(m.brep((3 * i, 0, 0), (3 * i + 1, 1, 1)), c) for i, c in enumerate((RED, BLUE))])
    m.part("no way", m.disk([(0, 0, 0), (0, 0, 0)], 0.1))
    m.write(folder / "losses.ifc")
    m = StepModel()
    sides = m.box((0, 0, 0), (1, 2, 3), False)
    m.lines[sides[0] - 10] = re.sub(r"\(#\d+\)", "()", m.lines[sides[0] - 10], count=1)
    shell = m.add(f"CLOSED_SHELL('',({','.join(f'#{i}' for i in sides)}))")
    m.part("part", m.add(f"MANIFOLD_SOLID_BREP('',#{shell})"))
    m.write(folder / "losses.step")
    m = StepModel()
    m.part("part", m.body())
    lost = ["OFFSET_CURVE_3D('',#10,0.,.F.,#11)", "B_SPLINE_CURVE_WITH_KNOTS('',3,(),.U.,.F.,.F.,(4,4),(0.,1.),.U.)"]
    other_lines(m.write(folder / "straight.step"), lost)
    m = IfcModel()
    m.part("part", m.drilled())
    lost = ["IFCOFFSETCURVE3D(#1,0.,.F.,#2)", "IFCBSPLINECURVEWITHKNOTS(3,(),.U.,.F.,.F.,(4,4),(0.,1.),.U.)"]
    other_lines(m.write(folder / "straight.ifc"), lost)


def told_by_python(source, target, **options):
    stats = (cad.stream_ifc_to_step if source.suffix == ".ifc" else cad.stream_step_to_ifc)(
        str(source), str(target), **options
    )
    return {field: stats.get(field, {}) for field in KINDS}


def told_by_program(source, target):
    run = subprocess.run([PROGRAM, source, target, "--quiet"], capture_output=True, text=True, check=True)
    told = {field: {} for field in KINDS}
    for field, mark in KINDS.items():
        for line in run.stderr.splitlines():
            if line.startswith(mark):
                kinds = line.split(": ", 1)[1].split(", ")
                told[field] = {kind: int(n) for n, kind in (k.split(" ", 1) for k in kinds)}
    return told, run.stderr


CASES = {"losses.ifc": "out.step", "losses.step": "out.ifc", "straight.ifc": "out.step", "straight.step": "out.ifc"}
installed = pytest.mark.skipif(PROGRAM is None, reason="the program isn't installed")


@pytest.mark.parametrize("name", CASES)
def test_python(name, tmp_path):
    losses(tmp_path)
    expected = json.loads((FIXTURES / "losses.json").read_text())[name]
    assert expected["drop_reasons"] or expected["edges_straightened"]
    assert (tmp_path / name).read_text() == (FIXTURES / name).read_text()
    for threads in (1, 3) if name.endswith(".step") else (None,):
        options = {"num_threads": threads} if threads else {}
        assert told_by_python(FIXTURES / name, tmp_path / CASES[name], **options) == expected


@installed
@pytest.mark.parametrize("name", CASES)
def test_program(name, tmp_path):
    told, _ = told_by_program(FIXTURES / name, tmp_path / CASES[name])
    assert told == json.loads((FIXTURES / "losses.json").read_text())[name]


@installed
def test_program_has_nothing_to_tell(tmp_path):
    source = FIXTURES / "ring.step"
    assert told_by_python(source, tmp_path / "a.ifc") == {field: {} for field in KINDS}
    assert told_by_program(source, tmp_path / "b.ifc")[1] == ""
