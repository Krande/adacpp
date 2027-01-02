"""One OffscreenRenderer used by several threads: its calls have to run one after another. And one picture, looked at.

What goes wrong otherwise ends the process or blocks it for ever, so every case runs in a process of its own (this file
as a script, with the name of the case) with a time limit. Skipped without a graphics adapter; a software one will do.
ADACPP_TEST_BACKEND asks for a backend, and ADACPP_TEST_REQUIRE_GPU=1 fails instead of skipping, without the module too.
"""

import gc
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

SECONDS = 1.0  # how long two threads work beside each other
TIME_LIMIT = 60  # of a process: only one that hangs gets there
NO_ADAPTER = 77
REQUIRED = os.environ.get("ADACPP_TEST_REQUIRE_GPU") == "1"

TRIANGLE = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32)
POSES = ([0, 0, 4], [1, 0, 3])


def make_renderer():
    from adacpp import _render

    try:
        r = _render.OffscreenRenderer(96, 64, os.environ.get("ADACPP_TEST_BACKEND", "auto"))
    except RuntimeError as e:
        if "no WebGPU adapter" in str(e):
            print(e)
            sys.exit(NO_ADAPTER)
        raise
    r.set_camera_controlled(True)
    r.camera.set_pose(POSES[0], [0, 0, 0], [0, 1, 0])
    r.add_mesh(TRIANGLE, color=[1, 0, 0, 1], double_sided=True)
    return r


def beside_render(r, steps):
    """Render in this thread while another repeats `steps`: each frame is one that some step leaves behind."""

    def frame():
        rgba = r.render()
        return rgba.shape, rgba.tobytes()

    first = frame()
    wanted = []
    for step in steps:
        step()
        wanted.append(frame())
    assert wanted[-1] == first, "the steps have to end where they began"
    rounds, errors = 0, []

    def work():
        nonlocal rounds
        try:
            while time.monotonic() < end:
                for step in steps:
                    step()
                rounds += 1
        except Exception as e:  # noqa: BLE001 - whatever it is, the main thread reports it
            errors.append(e)

    sys.setswitchinterval(1e-5)
    end = time.monotonic() + SECONDS
    thread = threading.Thread(target=work)
    thread.start()
    frames = wrong = 0
    while time.monotonic() < end or not frames:
        wrong += frame() not in wanted
        frames += 1
    thread.join()
    print(f"{frames} frames, {wrong} wrong, {rounds} rounds, errors: {errors}")
    assert not errors and not wrong and rounds
    assert frame() == wanted[-1]


def case_picture():
    r = make_renderer()
    print("adapter:", r.adapter)
    r.set_background(0, 0, 1)
    rgba = r.render()
    assert rgba.shape == (64, 96, 4) and rgba.dtype == np.uint8
    # The triangle covers the middle and no corner. It is lit, with a faint white highlight.
    red, green, blue, _ = rgba[32, 48].tolist()
    assert red > 200 and green == blue < 50, rgba[32, 48]
    for row, column in ((0, 0), (0, 95), (63, 0), (63, 95)):
        assert rgba[row, column, :3].tolist() == [0, 0, 255], (row, column, rgba[row, column])
    png = r.render_png()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (96, 64)


def case_resize():
    r = make_renderer()
    beside_render(r, [lambda: r.resize(64, 96), lambda: r.resize(96, 64)])


def case_clear():
    r = make_renderer()
    beside_render(r, [r.clear, lambda: r.add_mesh(TRIANGLE, color=[1, 0, 0, 1], double_sided=True)])


def case_add_and_remove():
    r = make_renderer()
    added = []
    beside_render(
        r,
        [
            lambda: added.append(r.add_mesh(TRIANGLE * 0.5, color=[0, 1, 0, 1], double_sided=True, on_top=True)),
            lambda: r.remove(added.pop()),
        ],
    )


def case_overlay():
    r = make_renderer()
    legend = json.dumps({"legend": {"header": ["a"], "gradient": [[0, 0, 1], [1, 0, 0]], "ticks": [1, 0]}})
    beside_render(r, [lambda: r.set_overlay(legend), lambda: r.set_overlay(None)])


def case_camera():
    r = make_renderer()
    camera = r.camera
    beside_render(
        r,
        [
            lambda: camera.set_pose(POSES[1], [0, 0, 0], [0, 1, 0]),
            lambda: camera.set_pose(POSES[0], [0, 0, 0], [0, 1, 0]),
        ],
    )


def case_pick():
    r = make_renderer()

    def pick():
        hit = r.pick(48, 32)
        assert hit["hit"] and abs(hit["world"][2]) < 1e-3, hit

    beside_render(r, [pick])


def case_second_render():
    r = make_renderer()
    beside_render(r, [r.render, r.render_png])


def write_glb(path):
    """TRIANGLE as the only mesh of a GLB."""
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": TRIANGLE.nbytes}],
        "bufferViews": [{"buffer": 0, "byteLength": TRIANGLE.nbytes}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": TRIANGLE.min(0).tolist(),
                "max": TRIANGLE.max(0).tolist(),
            }
        ],
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    data = TRIANGLE.tobytes()
    chunks = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(data), 0x004E4942) + data
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)


def case_inside_a_call():
    """load_glb() makes numpy arrays, which runs Python code inside the call: there a finalizer may use the renderer,
    another thread has to wait, and another renderer has not."""
    asarray = np.asarray
    inside = []
    # Before the first array: the module looks the function up once.
    np.asarray = lambda *args, **kwargs: (inside and inside.pop()(), asarray(*args, **kwargs))[1]
    r, other = make_renderer(), make_renderer()
    seen = {}

    class Finalized:
        def __del__(self):
            r.set_lighting(0.5, 0.5)
            r.camera.orbit(0, 0)
            seen["finalizer"] = r.size

    def during_the_call():
        cycle = Finalized()
        cycle.itself = cycle
        del cycle
        gc.collect()
        threads["other renderer"].start()
        threads["other renderer"].join(20)
        seen["other renderer is done"] = not threads["other renderer"].is_alive()
        for name in ("same renderer", "its camera"):
            threads[name].start()
            threads[name].join(0.2)
            seen[name + " waits"] = threads[name].is_alive()

    threads = {
        "other renderer": threading.Thread(target=other.render),
        "same renderer": threading.Thread(target=r.render),
        "its camera": threading.Thread(target=lambda: r.camera.distance),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "triangle.glb")
        write_glb(path)
        inside.append(during_the_call)
        r.load_glb(path)
    for thread in threads.values():
        thread.join()
    print(seen)
    assert seen == {
        "finalizer": [96, 64],
        "other renderer is done": True,
        "same renderer waits": True,
        "its camera waits": True,
    }


def case_exceptions():
    """A call that raises gives the renderer back, to a thread that waits as well as to a later call."""
    r = make_renderer()

    def fail():
        for call in (
            lambda: r.load_glb("does not exist.glb"),
            lambda: r.remove(12345),
            lambda: r.set_overlay("{"),
            lambda: r.set_camera(TRIANGLE, TRIANGLE),
        ):
            with pytest.raises((RuntimeError, IndexError, ValueError)):
                call()

    beside_render(r, [fail])
    thread = threading.Thread(target=fail)
    thread.start()
    thread.join()
    r.render()


def case_invalid_mesh():
    """add_mesh rejects out-of-bounds indices (all topologies) and invalid topology with ValueError without corrupting state."""
    r = make_renderer()
    before = r.render().tobytes()
    bad_tri = np.array([0, 1, 3], np.uint32)
    bad_pair = np.array([0, 3], np.uint32)
    morph = np.zeros_like(TRIANGLE)
    for call in (
        lambda: r.add_mesh(TRIANGLE, indices=bad_tri, topology="triangles"),
        lambda: r.add_mesh(TRIANGLE, indices=bad_tri, morph=morph, topology="triangles"),
        lambda: r.add_mesh(TRIANGLE, indices=bad_pair, topology="lines"),
        lambda: r.add_mesh(TRIANGLE, indices=bad_pair, topology="points"),
        lambda: r.add_mesh(TRIANGLE, topology="quads"),
    ):
        with pytest.raises(ValueError):
            call()
    assert r.render().tobytes() == before


def case_turns():
    """A thread that calls without a pause leaves the others their turn."""
    r = make_renderer()
    r.resize(512, 512)
    end = time.monotonic() + SECONDS
    calls = 0

    def loop():
        nonlocal calls
        while time.monotonic() < end:
            r.render_png()
            calls += 1

    thread = threading.Thread(target=loop)
    thread.start()
    turns = 0
    while time.monotonic() < end:
        r.set_lighting(0.5, 0.5)
        turns += 1
        time.sleep(0.001)
    thread.join()
    print(f"{turns} turns beside {calls} calls")
    assert turns >= calls // 4


CASES = {name[5:]: f for name, f in list(globals().items()) if name.startswith("case_")}


def run_case(name):
    command = [sys.executable, "-X", "faulthandler", os.path.abspath(__file__), name]
    try:
        p = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=TIME_LIMIT, check=False
        )
    except subprocess.TimeoutExpired as e:
        return None, f"not done after {TIME_LIMIT} s\n{e.output}"
    return p.returncode, p.stdout


@pytest.fixture(scope="module")
def results():
    if not REQUIRED:
        pytest.importorskip("adacpp._render")
    # The first alone: without an adapter there is no need to start the others. Then two at a time, of two threads each.
    names = list(CASES)
    done = {names[0]: run_case(names[0])}
    if done[names[0]][0] == NO_ADAPTER and not REQUIRED:
        pytest.skip(done[names[0]][1].strip())
    with ThreadPoolExecutor(2) as pool:
        done.update(zip(names[1:], pool.map(run_case, names[1:])))
    return done


@pytest.mark.parametrize("name", CASES)
def test_threads(results, name):
    code, output = results[name]
    print(output)  # pytest -rA shows it for a test that passed: the adapter, and how much was done
    assert code == 0, f"exit code {code}\n{output}"


def test_camera_of_its_own():
    """A CameraController that no renderer owns works as the one of a renderer does, without a renderer."""
    if not REQUIRED:
        pytest.importorskip("adacpp._render")
    from adacpp import _render

    camera = _render.CameraController()
    camera.set_viewport(200, 100)
    camera.set_pose([0, 0, 4], [0, 0, 0], [0, 1, 0])
    camera.fov = 30
    assert camera.aspect == 2 and camera.distance == pytest.approx(4) and camera.fov == pytest.approx(30)
    assert camera.pose()["eye"] == pytest.approx([0, 0, 4])


if __name__ == "__main__":
    CASES[sys.argv[1]]()
