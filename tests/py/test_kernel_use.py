"""Which files under src include a CAD kernel. New code goes through the project's own layer, src/kernel."""

import pathlib
import posixpath
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIST = pathlib.Path(__file__).with_name("kernel_use.txt")
# The conda package's test run ships tests/ without src/. Keyed on pyproject.toml, so that a checkout without the
# sources still fails.
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("checks the repository's sources; a packaged test run has no checkout", allow_module_level=True)

INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(?:<([^>\n]+)>|"([^"\n]+)")', re.MULTILINE)
# OCCT (every header of it, and nothing else, ends in .hxx), CGAL, Manifold, coal, ifcopenshell and gmsh.
KERNEL = re.compile(r".*\.hxx$|(CGAL|manifold|coal|ifcparse|ifcgeom|ifcopenshell)/|gmsh")
ADAPTERS = re.compile(r"src/kernel/[^/]+/")  # the only place for them
ADVICE = "Use a kernel through src/kernel instead (kernel.h; what it lacks is added there and in its adapters)."


def kernel_use(root):
    """{file: number of its kernel includes, 0 for a file that reaches one through another file of ours}"""
    paths = [p for p in (root / "src").rglob("*") if p.suffix in {".h", ".hpp", ".cpp", ".cc", ".cxx", ".inl", ".c"}]
    own, direct = {}, {}
    names = {p.relative_to(root).as_posix() for p in paths}
    for path in paths:
        name = path.relative_to(root).as_posix()
        found = [a or b for a, b in INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace"))]
        direct[name] = sum(1 for f in found if KERNEL.match(f))
        # Beside the file, or from a directory on the include path: whatever file of ours ends like it.
        near = [posixpath.normpath(posixpath.join(posixpath.dirname(name), f)) for f in found]
        own[name] = {n for n in near if n in names}
        for f, n in zip(found, near):
            if n not in names and not f.startswith("."):
                own[name] |= {other for other in names if other.endswith("/" + f)}
    reach = {n for n, count in direct.items() if count}
    while more := {n for n in names if n not in reach and own[n] & reach}:
        reach |= more
    return {n: direct[n] for n in reach if not ADAPTERS.match(n)}


def problems(used, listed):
    out = []
    for name in sorted(used.keys() | listed.keys()):
        now, was = used.get(name), listed.get(name)
        if was is None:
            what = f"includes a CAD kernel ({now} times)" if now else "reaches a CAD kernel through a file it includes"
            out.append(f"{name} {what} and is not on the list. {ADVICE}")
        elif now is None:
            out.append(f"{name} no longer uses a CAD kernel: take it off the list.")
        elif now > was:
            out.append(f"{name} has {now} includes of a CAD kernel, {was} are on the list. {ADVICE}")
        elif now < was:
            out.append(f"{name} has {now} includes of a CAD kernel: lower its number on the list from {was}.")
    return out


def read_list():
    lines = [line.split() for line in LIST.read_text().splitlines() if line and not line.startswith("#")]
    return {name: int(count) for count, name in lines}


def test_no_new_use_of_a_cad_kernel_outside_its_adapter():
    assert not (found := problems(kernel_use(ROOT), read_list())), "\n" + "\n".join(found)


@pytest.fixture
def tree(tmp_path):
    files = {
        "src/a.cpp": '#include <gp_Pnt.hxx>\n#  include "sub/n.h"\n// #include <TopoDS.hxx>\n#include <vector>\n',
        "src/sub/n.h": "#pragma once\n",
        "src/sub/user.cpp": '#include "../sub/n.h"\n',
        "src/kernel/occt/adapter.cpp": '#include "adapter.h"\n',
        "src/kernel/occt/adapter.h": "#include <gp_Pnt.hxx>\n",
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
