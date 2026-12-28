import struct

import numpy as np
import pytest
from ngeom_blob import Ngeom

import adacpp.cad as C


def test_mesh_spike_detects_crows_nest():
    # A compact unit square (2 body triangles) plus one vertex shot far out in +z,
    # referenced by a thin needle triangle — the classic tessellation "crows-nest".
    pos = np.array(
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.5, 0.5, 40.0],
        dtype=np.float32,
    )
    idx = np.array([0, 1, 2, 0, 2, 3, 0, 1, 4], dtype=np.uint32)
    s = C.mesh_spike_stats(pos, idx, 8.0, 4.0)
    assert s["triangles"] == 3
    assert s["max_spike"] > 4.0  # the outlier vertex is far past the body
    assert s["spike_tris"] >= 1  # the needle triangle touching it


def test_mesh_spike_clean_mesh_scores_low():
    # The same square WITHOUT the spike vertex — a compact body scores ~1 and flags nothing.
    pos = np.array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    s = C.mesh_spike_stats(pos, idx, 8.0, 4.0)
    assert s["triangles"] == 2
    assert s["max_spike"] < 4.0
    assert s["spike_tris"] == 0


def test_mesh_spike_stats_matches_mesh_method_on_stream(files_dir):
    # The free function and the Mesh.spike_stats method must agree on a real tessellated geom.
    st = C.IfcNgeomStream(str(files_dir / "my_test.ifc"))
    for nbytes, _meta in st:
        m = C.tessellate_stream(bytes(nbytes), "libtess2", 0.0, 10.0, {}, 1, 0.0)
        idx = np.asarray(m.indices)
        if not len(idx):
            continue
        method = m.spike_stats(8.0, 4.0)
        free = C.mesh_spike_stats(np.asarray(m.positions), idx, 8.0, 4.0)
        assert method == free
        break
    else:
        pytest.fail("no product in the fixture tessellated")


@pytest.mark.parametrize("points", [2, 3, 4])
def test_mesh_of_lines_has_no_spikes(points):
    # A curve-only body gives index pairs, not triangles, whatever their number is a multiple of.
    g = Ngeom()
    curve_set = 67
    line = b"".join(struct.pack("<3d", i, i % 2, 0) for i in range(points))
    root = g.add(curve_set, struct.pack("<ii", 1, points) + line)
    m = C.tessellate_stream(g.blob(root), "libtess2", 0.0, 10.0, {}, 1, 0.0)
    assert m.mesh_type == C.MeshType.LINES and len(m.indices) == 2 * (points - 1)
    assert m.spike_stats() == {"max_spike": 0.0, "spike_tris": 0, "triangles": 0}


def test_empty_mesh_has_no_spikes():
    m = C.tessellate_stream(b"", "libtess2", 0.0, 10.0, {}, 1, 0.0)
    assert not len(m.positions) and not len(m.indices)
    assert m.spike_stats() == {"max_spike": 0.0, "spike_tris": 0, "triangles": 0}
