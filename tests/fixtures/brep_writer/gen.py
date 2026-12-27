"""Write the files beside this one, with the installed adacpp.

forms.ifc: made in tests/py/test_ifc_to_step_forms.py. ring.step: a red block with a ring-shaped cavity of one face. The
other two are what the native module makes of them; the browser's module has to make the same.
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "py"))

from test_ifc_to_step_forms import RED, forms
from test_step_ring_cavities import SIZE, ring
from test_step_shared_edges import box, solid

from adacpp import cad

forms().write(HERE / "forms.ifc")
cad.stream_ifc_to_step(str(HERE / "forms.ifc"), str(HERE / "forms.step"))
blob = solid(lambda g: box(g, size=SIZE), lambda g: ring(g, 1.0))
cad.stream_ngeom_to_step([("block", blob, (*RED, 1.0), [])], str(HERE / "ring.step"))
cad.stream_step_to_ifc(str(HERE / "ring.step"), str(HERE / "ring.ifc"), num_threads=1)
