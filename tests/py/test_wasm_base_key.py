"""tools/wasm_base_key.py: what makes a new wasm base image, and what does not."""

import importlib.util
import pathlib
import shutil

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
# The conda package's test run ships tests/ without tools/. Keyed on pyproject.toml, so that a checkout without the script
# still fails.
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("checks a script of the repository; a packaged test run has no checkout", allow_module_level=True)

spec = importlib.util.spec_from_file_location("wasm_base_key", ROOT / "tools" / "wasm_base_key.py")
wasm_base_key = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wasm_base_key)


@pytest.fixture
def repo(tmp_path):
    for name in ("pixi.toml", "CMakePresets.json"):
        shutil.copy(ROOT / name, tmp_path / name)
    for name in ("cmake", "deploy"):
        shutil.copytree(ROOT / name, tmp_path / name)
    return tmp_path


def changed(repo, name, old, new):
    """Which images get a new key when `old` becomes `new` in the file."""
    before = {image: wasm_base_key.key(image, repo) for image in ("occt", "gmsh")}
    path = repo / name
    text = path.read_text("utf-8")
    assert old in text
    path.write_text(text.replace(old, new), "utf-8")
    return {image for image, was in before.items() if wasm_base_key.key(image, repo) != was}


def test_unrelated_changes_keep_the_key(repo):
    assert changed(repo, "pixi.toml", "[feature.tidy.", "[feature.tidy2.") == set()
    assert changed(repo, "pixi.toml", "wbuild-stepglb = { cmd = ", 'extra = "true"\nwbuild-stepglb = { cmd = ') == set()
    assert changed(repo, "CMakePresets.json", '"RelwithDebInfo"', '"Release"') == set()


@pytest.mark.parametrize(
    "name, old, new, images",
    [
        ("pixi.toml", 'emscripten = "==4.0.9"', 'emscripten = "==5.0.3"', {"occt", "gmsh"}),
        ("pixi.toml", "pyodide xbuildenv install ", "pyodide xbuildenv install --force ", {"occt", "gmsh"}),
        ("pixi.toml", "--target occt_external", "--target occt_external -j2", {"occt"}),
        ("CMakePresets.json", '"ADACPP_WITH_GMSH": "ON"', '"ADACPP_WITH_GMSH": "OFF"', {"occt", "gmsh"}),
        ("cmake/wasm_occt.cmake", '"V8_0_0"', '"V8_0_1"', {"occt", "gmsh"}),
        ("cmake/wasm_gmsh.cmake", '"4.15.2"', '"4.16.0"', {"gmsh"}),
        ("cmake/patches/gmsh/cxx17_for_occt.patch", "17", "20", {"gmsh"}),
        ("deploy/Dockerfile.occt-wasm-base", "busybox:stable-musl", "busybox:stable", {"occt"}),
    ],
)
def test_build_inputs_change_the_key(repo, name, old, new, images):
    assert changed(repo, name, old, new) == images


def test_a_renamed_input_is_an_error(repo):
    path = repo / "pixi.toml"
    path.write_text(path.read_text("utf-8").replace("build-occt-wasm = ", "build-occt = "), "utf-8")
    with pytest.raises(KeyError):
        wasm_base_key.key("occt", repo)
