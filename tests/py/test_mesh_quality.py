"""Per-element mesh quality (mesh_quality.h): the Python binding against the hex-sweep mesher's
numpy reference, through the committed fixture (tests/fixtures/meshq/meshq_cases.json, written by
that reference) -- the same fixture the adacpp_meshq wasm module is checked against in node
(tools/test_meshq_wasm.mjs), so the worker and the browser agree element by element."""

import json

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")


@pytest.fixture
def cases(files_dir):
    return json.loads((files_dir.parent / "tests" / "fixtures" / "meshq" / "meshq_cases.json").read_text())["cases"]


def _run(case):
    nodes = np.asarray(case["nodes"], dtype=np.float64).reshape(-1, 3)
    conn = np.asarray(case["conn"], dtype=np.int32)
    return cad.mesh_quality(nodes, conn, case["etype"])


def test_every_element_type_is_covered(cases):
    assert sorted(c["etype"] for c in cases) == ["hex20", "hex8", "tet10", "tet4", "wedge15", "wedge6"]


@pytest.mark.parametrize("i", range(6))
def test_matches_the_numpy_reference(cases, i):
    case = cases[i]
    q = _run(case)
    np.testing.assert_allclose(q["sj"], case["sj"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(q["ar"], case["ar"], rtol=1e-12)
    assert q["inverted"].tolist() == case["inverted"]
    assert q["inverted"].dtype == np.uint8


def test_a_perfect_hex_and_an_inverted_one():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    q = cad.mesh_quality(nodes, np.arange(8, dtype=np.int32), "hex8")
    assert q["sj"][0] == pytest.approx(1.0) and q["ar"][0] == pytest.approx(1.0) and q["inverted"][0] == 0
    q = cad.mesh_quality(nodes, np.array([4, 5, 6, 7, 0, 1, 2, 3], dtype=np.int32), "hex8")  # mirrored
    assert q["sj"][0] == pytest.approx(-1.0) and q["inverted"][0] == 1


@pytest.mark.parametrize(
    "conn, etype, err",
    [
        (np.arange(7, dtype=np.int32), "hex8", ValueError),
        (np.arange(8, dtype=np.int32), "pyramid5", ValueError),
        (np.array([0, 1, 2, 9], dtype=np.int32), "tet4", IndexError),
    ],
)
def test_bad_input_raises(conn, etype, err):
    with pytest.raises(err):
        cad.mesh_quality(np.zeros((8, 3)), conn, etype)
