"""What ``boolean`` and ``cut_surfaces`` tell about their results.

The kernel can give a wrong solid without an error. The result still is what comes back, with a warning where a check
refused it. Whether a check finds what it should is tested with spoilt kernels in tests/cad/test_combine.cpp.
"""

import math
import warnings

import pytest

from adacpp import cad

OPS = {"DIFFERENCE": "usual", "UNION": "bounds", "INTERSECTION": "bounds"}


def moved(shape, x=0.0, y=0.0, z=0.0):
    return cad.transform(shape, [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z])


def boolean(*args, **kwargs):
    """The result, its report and the texts of the warnings."""
    report = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = cad.boolean(*args, report=report, **kwargs)
    assert all(w.category is cad.DoubtfulResultWarning for w in caught)
    assert len(report) == 1
    return result, report[0], [str(w.message) for w in caught]


@pytest.fixture
def pair():
    return cad.make_box(4, 4, 2), moved(cad.make_cylinder(1, 4), 0.5, 0.5, -2)


def test_the_warning_is_a_runtime_warning():
    assert issubclass(cad.DoubtfulResultWarning, RuntimeWarning)
    assert cad.DoubtfulResultWarning.__module__ == "adacpp.cad"


@pytest.mark.parametrize("op", OPS)
def test_right_results_are_checked_without_a_warning(op, pair):
    for compare, level in ((False, OPS[op]), (True, "full")):
        result, report, said = boolean(op, *pair, compare_volumes=compare)
        assert (report, said) == ({"checked": level, "unchecked": "", "doubt": ""}, [])
        assert cad.serialize(result) == cad.serialize(cad.boolean(op, *pair))


def test_a_result_is_checked_as_an_operand_again(pair):
    plate, tool = pair
    once, _, _ = boolean("DIFFERENCE", plate, tool)  # a compound with one solid
    _, report, said = boolean("DIFFERENCE", once, moved(cad.make_box(1, 1, 9), -0.5, -0.5))
    assert report["checked"] == "usual" and not said


@pytest.mark.parametrize("op", OPS)
def test_what_is_no_closed_solid_is_not_checked(op):
    box = cad.make_box(2, 2, 2)
    below = cad.make_halfspace([0, 0, 0], [0, 0, 1], False)
    for a, b, why in (
        (box, below, "a solid that is not closed"),
        (cad.faces(box)[0], box, "not a solid"),
    ):
        _, report, said = boolean(op, a, b, compare_volumes=True)
        assert report["checked"] == "none" and why in report["unchecked"]
        assert not said


def test_a_doubtful_result_comes_back_with_a_warning():
    """Two solids that touch along a line: the kernel can make one solid of them with the second as its cavity.

    Another version of the kernel may do it right, and there has to be no warning then."""
    for size, h, x, y in (((1, 2, 1), 2, 0, 2), ((3, 4, 4), 3, -1, 3), ((4, 4, 3), 2, -1, 3)):
        box, bar = cad.make_box(*size), moved(cad.make_cylinder(1, h), x, y)
        both = cad.volume(box) + cad.volume(bar)
        result, report, said = boolean("UNION", box, bar)
        volume = cad.volume(result)
        assert bool(said) == bool(report["doubt"]) == (not math.isclose(volume, both, rel_tol=1e-3))
        if said:
            assert said == [f"boolean: the UNION may be wrong: {report['doubt']}"]
            assert f"its volume is {volume:.6g}" in said[0]


def test_cut_surfaces_reports_each_cut():
    box = cad.make_box(10, 10, 2)
    cutters = [moved(cad.make_cylinder(1, 4), -2, -2, -2), cad.make_halfspace([0, 0, 0], [0, 0, 1], False)]
    cutters.append(moved(cad.make_cylinder(1, 4), 2, 2, -2))
    report = ["there before"]
    plain = cad.cut_surfaces(box, cutters, 0.1, 1e-4)
    assert cad.cut_surfaces(box, cutters, 0.1, 1e-4, report=report) == plain
    assert report[0] == "there before"
    assert [r["checked"] for r in report[1:]] == ["usual", "none", "usual"]
    assert sorted(s[0] for s in plain) == ["Cylinder", "Cylinder", "Plane"]
    assert sum(math.isclose(abs(s[1][2]), 1) for s in plain) == 1


def test_errors_are_as_they_were(pair):
    plate, _ = pair
    nothing = cad.boolean("DIFFERENCE", plate, cad.faces(plate)[0])  # an empty handle
    with pytest.raises(RuntimeError, match="^boolean: unknown op 'NOPE'$"):
        cad.boolean("NOPE", plate, plate)
    for cutters in ([nothing], [plate, nothing]):
        with pytest.raises(RuntimeError, match="^cut_surfaces: boolean cut failed$"):
            cad.cut_surfaces(plate, cutters, 0.1, 1e-4)
    assert cad.cut_surfaces(plate, [], 0.1, 1e-4) == []
    assert cad.cut_surfaces(nothing, [], 0.1, 1e-4) == []
