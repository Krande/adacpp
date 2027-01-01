"""Write the files beside this one, with the installed adacpp.

forms.ifc: made in tests/py/test_ifc_to_step_forms.py. ring.step: a red block with a ring-shaped cavity of one face. The
other two are what the native module makes of them; the browser's module has to make the same.

open.step: made in tests/py/test_open_shells.py, a surface of a cylinder, and a surface model with an open and a closed
shell. open.ifc is what the native module makes of it, and open_again.step what it makes of that.

losses.ifc, losses.step: made in tests/py/test_writer_losses.py, with something in each that can't be written. losses.json
has what is missing, which every way to convert them has to tell. straight.ifc, straight.step: the same for edges whose
curve can't be read.
"""

import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "py"))

from test_ifc_to_step_forms import RED, forms
from test_open_shells import surfaces
from test_step_ring_cavities import SIZE, ring
from test_step_shared_edges import box, solid
from test_writer_losses import CASES, losses, told_by_python

from adacpp import cad

forms().write(HERE / "forms.ifc")
cad.stream_ifc_to_step(str(HERE / "forms.ifc"), str(HERE / "forms.step"))
blob = solid(lambda g: box(g, size=SIZE), lambda g: ring(g, 1.0))
cad.stream_ngeom_to_step([("block", blob, (*RED, 1.0), [])], str(HERE / "ring.step"))
cad.stream_step_to_ifc(str(HERE / "ring.step"), str(HERE / "ring.ifc"), num_threads=1)
surfaces().write(HERE / "open.step")
cad.stream_step_to_ifc(str(HERE / "open.step"), str(HERE / "open.ifc"), num_threads=1)
cad.stream_ifc_to_step(str(HERE / "open.ifc"), str(HERE / "open_again.step"))

losses(HERE)
with tempfile.TemporaryDirectory() as out:
    told = {name: told_by_python(HERE / name, pathlib.Path(out) / "out") for name in CASES}
(HERE / "losses.json").write_text(json.dumps(told, indent=4, sort_keys=True) + "\n")
