"""The key of a published wasm base image: a hash of what its contents are built from.

    python tools/wasm_base_key.py occt|gmsh [--show]

publish-occt-wasm-base.yaml and publish-gmsh-wasm-base.yaml tag each image `inputs-<key>` and build only when no image has
the current key. They start on any change to pixi.toml or CMakePresets.json, and most of those have nothing to do with the
two libraries. Only the standard library is used, so the check needs no pixi environment.

Whole files are hashed where a file is about nothing else (a changed comment then costs a build, never a stale image).
From pixi.toml and CMakePresets.json only the named entries count; a missing one is an error, so that a rename cannot
quietly drop an input.
"""

import argparse
import hashlib
import json
import pathlib

import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRESET = "wasm-pyodide"
# Raise it when the publish workflows change what they put in an image: the workflow files are not hashed.
LAYOUT = 1

FILES = {
    "occt": ["cmake/wasm_occt.cmake", "deploy/Dockerfile.occt-wasm-base"],
    # gmsh compiles against OCCT's headers, so what makes a new OCCT makes a new gmsh.
    "gmsh": ["cmake/wasm_gmsh.cmake", "cmake/wasm_occt.cmake", "deploy/Dockerfile.gmsh-wasm-base"],
}
FOLDERS = {"occt": [], "gmsh": ["cmake/patches/gmsh"]}
TASKS = {"occt": ["xbuildenv-install", "build-occt-wasm"], "gmsh": ["xbuildenv-install", "build-gmsh-wasm"]}


def _command(task) -> str:
    return task if isinstance(task, str) else task["cmd"]


def _preset(root: pathlib.Path, name: str) -> dict:
    """The preset and the ones it inherits from, by name."""
    presets = {p["name"]: p for p in json.loads((root / "CMakePresets.json").read_text("utf-8"))["configurePresets"]}
    found, todo = {}, [name]
    while todo:
        current = todo.pop()
        if current in found:
            continue
        found[current] = presets[current]
        parents = presets[current].get("inherits", [])
        todo += [parents] if isinstance(parents, str) else parents
    return found


def inputs(image: str, root: pathlib.Path = ROOT) -> dict:
    """Every input of the image, by name."""
    features = tomllib.loads((root / "pixi.toml").read_text("utf-8"))["feature"]
    toolchain = features["wasm"]["target"]["linux-64"]["dependencies"]
    found = {
        "layout": LAYOUT,
        "emscripten": toolchain["emscripten"],
        "pyodide-build": toolchain["pyodide-build"],
        "cmake": features["common"]["dependencies"]["cmake"],
        "preset": _preset(root, PRESET),
    }
    for task in TASKS[image]:
        found[f"task {task}"] = _command(features["wasm"]["tasks"][task])
    files = [root / name for name in FILES[image]]
    for folder in FOLDERS[image]:
        files += sorted(p for p in (root / folder).rglob("*") if p.is_file())
    for path in files:
        found[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def key(image: str, root: pathlib.Path = ROOT) -> str:
    return hashlib.sha256(json.dumps(inputs(image, root), sort_keys=True).encode()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", choices=sorted(FILES))
    parser.add_argument("--show", action="store_true", help="print the inputs instead of the key")
    args = parser.parse_args()
    print(json.dumps(inputs(args.image), indent=2) if args.show else key(args.image))


if __name__ == "__main__":
    main()
