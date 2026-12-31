"""Which files under src include a CAD kernel, or the own headers of an adapter for one. New code goes through the
project's own layer, src/kernel."""

import pathlib
import posixpath
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIST = pathlib.Path(__file__).with_name("kernel_use.txt")
ADAPTER_LIST = pathlib.Path(__file__).with_name("adapter_use.txt")
# The conda package's test run ships tests/ without src/. Keyed on pyproject.toml, so that a checkout without the
# sources still fails.
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("checks the repository's sources; a packaged test run has no checkout", allow_module_level=True)

INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(?:<([^>\n]+)>|"([^"\n]+)")', re.MULTILINE)
# OCCT (every header of it, and nothing else, ends in .hxx), CGAL, Manifold, coal, ifcopenshell and gmsh.
KERNEL = re.compile(r".*\.hxx$|(CGAL|manifold|coal|ifcparse|ifcgeom|ifcopenshell)/|gmsh")
ADAPTERS = re.compile(r"src/kernel/[^/]+/")  # the only place for them
ADVICE = "Use a kernel through src/kernel instead (kernel.h; what it lacks is added there and in its adapters)."
ADAPTER_ADVICE = "Use the interface in src/kernel/kernel.h instead, and add there what it lacks."


def includes(root):
    """{file: [(included path, the files of ours it can mean)], one entry for each include}"""
    paths = [p for p in (root / "src").rglob("*") if p.suffix in {".h", ".hpp", ".cpp", ".cc", ".cxx", ".inl", ".c"}]
    names = {p.relative_to(root).as_posix() for p in paths}
    out = {}
    for path in paths:
        name = path.relative_to(root).as_posix()
        out[name] = []
        for a, b in INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace")):
            f = a or b
            # Beside the file, or from a directory on the include path: whatever file of ours ends like it.
            near = posixpath.normpath(posixpath.join(posixpath.dirname(name), f))
            if near in names:
                meant = {near}
            elif not f.startswith("."):
                meant = {other for other in names if other.endswith("/" + f)}
            else:
                meant = set()
            out[name].append((f, meant))
    return out


def kernel_use(root):
    """{file: number of its kernel includes, 0 for a file that reaches one through another file of ours}"""
    found = includes(root)
    direct = {n: sum(1 for f, _ in found[n] if KERNEL.match(f)) for n in found}
    own = {n: {other for _, meant in found[n] for other in meant} for n in found}
    reach = {n for n, count in direct.items() if count}
    while more := {n for n in found if n not in reach and own[n] & reach}:
        reach |= more
    return {n: direct[n] for n in reach if not ADAPTERS.match(n)}


def adapter_use(root):
    """{file outside src/kernel: number of its includes of an adapter's own files}"""
    counts = {
        name: sum(1 for _, meant in found if any(map(ADAPTERS.match, meant)))
        for name, found in includes(root).items()
        if not name.startswith("src/kernel/")
    }
    return {name: count for name, count in counts.items() if count}


def problems(used, listed, what="a CAD kernel", advice=ADVICE):
    out = []
    for name in sorted(used.keys() | listed.keys()):
        now, was = used.get(name), listed.get(name)
        if was is None:
            how = f"includes {what} ({now} times)" if now else f"reaches {what} through a file it includes"
            out.append(f"{name} {how} and is not on the list. {advice}")
        elif now is None:
            out.append(f"{name} no longer uses {what}: take it off the list.")
        elif now > was:
            out.append(f"{name} has {now} includes of {what}, {was} are on the list. {advice}")
        elif now < was:
            out.append(f"{name} has {now} includes of {what}: lower its number on the list from {was}.")
    return out


def adapter_problems(used, listed):
    return problems(used, listed, "an adapter's own headers", ADAPTER_ADVICE)


def read_list(path):
    lines = [line.split() for line in path.read_text().splitlines() if line and not line.startswith("#")]
    return {name: int(count) for count, name in lines}


def test_no_new_use_of_a_cad_kernel_outside_its_adapter():
    assert not (found := problems(kernel_use(ROOT), read_list(LIST))), "\n" + "\n".join(found)


def test_no_new_use_of_an_adapter_from_outside_the_layer():
    assert not (found := adapter_problems(adapter_use(ROOT), read_list(ADAPTER_LIST))), "\n" + "\n".join(found)


@pytest.fixture
def tree(tmp_path):
    files = {
        "src/a.cpp": '#include <gp_Pnt.hxx>\n#  include "sub/n.h"\n// #include <TopoDS.hxx>\n#include <vector>\n',
        "src/sub/n.h": "#pragma once\n",
        "src/sub/user.cpp": '#include "../sub/n.h"\n',
        "src/kernel/occt/adapter.cpp": '#include "adapter.h"\n',
        "src/kernel/occt/adapter.h": "#include <gp_Pnt.hxx>\n",
        "src/kernel/layer.h": "#pragma once\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert kernel_use(tmp_path) == {"src/a.cpp": 1}
    return tmp_path


@pytest.mark.parametrize(
    ("file", "text", "message"),
    [
        ("src/new.cpp", "#include <CGAL/Nef_3.h>\n", "src/new.cpp includes a CAD kernel (1 times) and is not"),
        ("src/a.cpp", "#include <a.hxx>\n#include <b.hxx>\n", "src/a.cpp has 2 includes of a CAD kernel, 1 are"),
        ("src/sub/n.h", "#include <manifold/manifold.h>\n", "src/sub/user.cpp reaches a CAD kernel through"),
        ("src/a.cpp", "\n", "src/a.cpp no longer uses a CAD kernel: take it off the list."),
        ("src/kernel/layer.cpp", '#include "coal/BVH.h"\n', "src/kernel/layer.cpp includes a CAD kernel"),
        ("src/kernel/layer.cpp", '#include "occt/adapter.h"\n', "src/kernel/layer.cpp reaches a CAD kernel"),
    ],
)
def test_the_check_finds(tree, file, text, message):
    (tree / file).write_text(text)
    found = problems(kernel_use(tree), {"src/a.cpp": 1})
    assert any(line.startswith(message) for line in found), found


def test_a_number_can_only_go_down():
    assert problems({"a.cpp": 1}, {"a.cpp": 2}) == [
        "a.cpp has 1 includes of a CAD kernel: lower its number on the list from 2."
    ]


@pytest.mark.parametrize(
    ("file", "include"),
    [
        ("src/a.cpp", '"kernel/occt/adapter.h"'),  # on the kernel list already
        ("src/sub/new.cpp", '"../kernel/occt/adapter.h"'),  # beside the file
        ("src/sub/new.cpp", "<occt/adapter.h>"),  # by the include path
        ("src/sub/new.cpp", '"occt/entry.h"'),  # a header that includes no kernel itself
    ],
)
def test_an_include_of_an_adapter_header_is_refused(tree, file, include):
    (tree / "src/kernel/occt/entry.h").write_text("#pragma once\n")
    kernel = "#include <gp_Pnt.hxx>\n" if file == "src/a.cpp" else ""
    (tree / file).write_text(f"{kernel}#include {include}\n")
    assert adapter_problems(adapter_use(tree), {}) == [
        f"{file} includes an adapter's own headers (1 times) and is not on the list. {ADAPTER_ADVICE}"
    ]


@pytest.mark.parametrize(
    ("file", "include"),
    [
        ("src/sub/new.cpp", '"../kernel/layer.h"'),
        ("src/sub/new.cpp", '"kernel/layer.h"'),
        ("src/kernel/registration.cpp", '"occt/adapter.h"'),  # the layer registers its adapters
    ],
)
def test_the_layer_and_its_headers_are_free_to_include(tree, file, include):
    (tree / file).write_text(f"#include {include}\n")
    assert adapter_use(tree) == {}


def test_the_number_of_adapter_includes_can_only_go_down(tree):
    (tree / "src/new.cpp").write_text('#include "kernel/occt/adapter.h"\n')
    used = adapter_use(tree)
    assert adapter_problems(used, {"src/new.cpp": 2}) == [
        "src/new.cpp has 1 includes of an adapter's own headers: lower its number on the list from 2."
    ]
    (tree / "src/new.cpp").write_text('#include "kernel/occt/adapter.h"\n' * 2)
    assert adapter_problems(adapter_use(tree), used) == [
        f"src/new.cpp has 2 includes of an adapter's own headers, 1 are on the list. {ADAPTER_ADVICE}"
    ]
