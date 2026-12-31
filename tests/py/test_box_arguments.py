"""A box takes an origin and a size of 3 numbers each; anything else is refused with a ValueError that names it.

The numbers were read without a look at how many there are: with fewer, a box got what lay in memory behind them, and a
list of sizes shorter than that of the origins ended the process. So each call runs in a process of its own.
"""

import json
import re
import subprocess
import sys

import pytest

from adacpp import cadit

RUN = """
import json, sys
import adacpp.cad, adacpp.cadit, adacpp.geom, adacpp.visit
module, name, args = json.loads(sys.argv[1])
try:
    getattr(getattr(adacpp, module), name)(*args)
    answer = ["nothing", ""]
except Exception as e:
    answer = [type(e).__name__, str(e)]
with open(sys.argv[2], "w") as f:  # OCCT prints to stdout as well
    json.dump(answer, f)
"""

O, D = [0, 0, 0], [1, 2, 3]
ONE = {
    "short origin": ([[0, 0], D], "box_origin has 2 numbers, needs 3"),
    "empty size": ([O, []], "box_dims has 0 numbers, needs 3"),
    "long size": ([O, [1, 2, 3, 4]], "box_dims has 4 numbers, needs 3"),
}
MANY = {
    "one size short": ([[O, O], [D]], "box_dims has 1 entries, needs 2: box 1 has no size"),
    "one origin short": ([[O], [D, D]], "box_origins has 1 entries, needs 2: box 1 has no origin"),
    "short origin": ([[O, [0, 0]], [D, D]], "box_origins[1] has 2 numbers, needs 3"),
    "empty size": ([[O, O], [D, []]], "box_dims[1] has 0 numbers, needs 3"),
}
CASES = [
    *(("cadit", "write_box_to_step", True, *ONE[c]) for c in ONE),
    *(("cadit", "write_boxes_to_step", True, *MANY[c]) for c in MANY),
    *(("cadit", "write_boxes_to_gltf", True, *MANY[c]) for c in MANY),
    *(("visit", "get_box_mesh", False, *ONE[c]) for c in ONE),
    ("geom", "Box", False, [[0, 0], 1, 2, 3], "Box: origin has 2 numbers, needs 3"),
]


@pytest.mark.parametrize("module, name, writes, args, message", CASES)
def test_a_box_with_a_wrong_number_of_values_is_refused(module, name, writes, args, message, tmp_path):
    out, answer = tmp_path / "out", tmp_path / "answer.json"
    call = json.dumps([module, name, [str(out), *args] if writes else args])
    proc = subprocess.run(
        [sys.executable, "-c", RUN, call, str(answer)], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr[-500:]}"
    assert json.loads(answer.read_text()) == ["ValueError", message]
    assert not out.exists()


def test_right_boxes_are_written(tmp_path):
    def points(path):
        text = path.read_text()
        return {
            tuple(map(float, p.split(","))) for p in re.findall(r"CARTESIAN_POINT\('',\(([^()]*,[^()]*,[^()]*)\)", text)
        }

    def corners(o, d):
        return {tuple(o[i] + d[i] * (n >> i & 1) for i in range(3)) for n in range(8)}

    cadit.write_box_to_step(str(tmp_path / "one.step"), O, D)
    assert corners(O, D) <= points(tmp_path / "one.step")
    cadit.write_boxes_to_step(str(tmp_path / "two.step"), [O, (5, 5, 5)], [D, (1, 1, 1)])
    assert corners(O, D) | corners((5, 5, 5), (1, 1, 1)) <= points(tmp_path / "two.step")
    cadit.write_boxes_to_step(str(tmp_path / "none.step"), [], [])
    assert (tmp_path / "none.step").exists()
