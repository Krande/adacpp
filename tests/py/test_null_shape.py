"""A function that needs a shape raises on an empty handle instead of ending the process.

OCCT returns a null shape for a boolean without a result, such as a solid minus a face. Asking such a
shape for its type reads through a null pointer. Each call runs in a process of its own: a crash fails
its test alone.
"""

import subprocess
import sys

import pytest

RUN = """
import sys
import adacpp.cad as cad

corners = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
face = cad.build_filled_face([[0.0, *a, *b] for a, b in zip(corners, corners[1:] + corners[:1])])
box = cad.make_box(2, 2, 2)
null = cad.boolean("DIFFERENCE", box, face)
cells = cad.PlateState()
try:
    result = eval(sys.argv[1])
except RuntimeError as e:
    print("RuntimeError:", e)
else:
    print("returned", result)
"""

CALLS = [
    ("cad.shape_type(null)", "shape_type: ShapeHandle is null"),
    ("cad.center_of_mass(null)", "center_of_mass: ShapeHandle is null"),
    ("cad.shape_centroid(null)", "shape_centroid: ShapeHandle is null"),
    ("cad.face_surface_type(null)", "face_surface_type: ShapeHandle is null"),
    ("cad.is_planar_face(null)", "is_planar_face: ShapeHandle is null"),
    ("cad.face_to_advanced_face(null)", "face_to_advanced_face: ShapeHandle is null"),
    ("cad.edge_values(null, [0.0, 1.0])", "edge_values: ShapeHandle is null"),
    ("cad.edge_parameter_range(null)", "edge_parameter_range: ShapeHandle is null"),
    ("cad.wire_points(null)", "wire_points: ShapeHandle is null"),
    ("cad.free_faces([null])", "free_faces: ShapeHandle is null at index 0"),
    ("cad.free_faces([box, null])", "free_faces: ShapeHandle is null at index 1"),
    ("cells.centroid(cells.add(null))", "PlateState.centroid: ShapeHandle is null"),
    ("cells.to_brep([cells.add(box), cells.add(null)])", "PlateState.to_brep: ShapeHandle is null"),
    ("(cells.add(null), cells.to_brep())", "PlateState.to_brep: ShapeHandle is null"),
]


@pytest.mark.parametrize("call, message", CALLS, ids=[call for call, _ in CALLS])
def test_null_shape_raises(call, message):
    run = subprocess.run([sys.executable, "-c", RUN, call], capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0, f"exit code {run.returncode}: {run.stderr[-2000:]}"
    assert run.stdout.strip() == f"RuntimeError: {message}"
