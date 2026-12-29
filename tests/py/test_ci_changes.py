"""tools/ci_changes.py: which CI jobs a pull request may leave out, and that its lists still fit the sources."""

import importlib.util
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]

if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("checks a script of the repository; a packaged test run has no checkout", allow_module_level=True)

spec = importlib.util.spec_from_file_location("ci_changes", ROOT / "tools" / "ci_changes.py")
ci_changes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci_changes)


def git(root, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    done = subprocess.run(["git", "-C", str(root), *identity, *args], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def commit(root, *paths):
    for path in paths:
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text((file.read_text() if file.exists() else "") + "line\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "change")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    """A repository on a branch `work`, made from the first commit of `main`."""
    git(tmp_path, "init", "-q", "-b", "main")
    commit(tmp_path, "src/cad/a.cpp", "src/render/r.cpp", "docs/d.md")
    git(tmp_path, "checkout", "-q", "-b", "work")
    return tmp_path


def runs(repo, base="main", event="pull_request"):
    return {job: ci_changes.decide(job, event, base, repo)[0] for job in ("main", "render")}


@pytest.mark.parametrize(
    "paths, main, render",
    [
        (["src/render/r.cpp"], False, True),
        (["tests/cpp/test_ocean.cpp", "docs/d.md"], False, True),
        (["src/cad/a.cpp"], True, False),
        (["tests/py/test_a.py", "CMakeLists.txt", "tools/b.py"], True, False),
        (["src/cad/a.cpp", "src/render/r.cpp"], True, True),
        (["docs/d.md"], False, False),
        (["third_party/meshoptimizer/src/a.cpp"], True, True),  # both build it
        (["src/new/a.cpp"], True, True),
        (["src/renderer.cpp"], True, True),  # not in src/render/
        (["new.txt"], True, True),
        (["docs/d.md", "pixi.toml"], True, True),
        (["docs/d.md", "pixi.lock"], True, True),
        (["docs/d.md", ".github/workflows/x.yaml"], True, True),
        (["docs/d.md", "tools/ci_changes.py"], True, True),
    ],
)
def test_what_a_change_runs(repo, paths, main, render):
    commit(repo, *paths)
    assert runs(repo) == {"main": main, "render": render}


def test_every_commit_of_the_branch_counts(repo):
    commit(repo, "src/cad/a.cpp")
    commit(repo, "docs/d.md")
    assert runs(repo)["main"]


def test_a_later_commit_on_the_base_branch_does_not_count(repo):
    commit(repo, "docs/d.md")
    git(repo, "checkout", "-q", "main")
    commit(repo, "src/cad/a.cpp")
    git(repo, "checkout", "-q", "work")
    assert not runs(repo)["main"]


def test_the_merge_with_the_base_branch_has_only_the_changes_of_the_branch(repo):
    commit(repo, "docs/d.md")
    git(repo, "checkout", "-q", "main")
    commit(repo, "src/cad/a.cpp")
    git(repo, "checkout", "-q", "-b", "merged")
    git(repo, "merge", "-q", "--no-edit", "work")
    assert ci_changes.changed_files("main", repo) == ["docs/d.md"]


def test_a_moved_and_a_deleted_file_count_where_they_were(repo):
    git(repo, "mv", "src/cad/a.cpp", "docs/a.cpp")
    git(repo, "commit", "-q", "-m", "move")
    assert ci_changes.changed_files("main", repo) == ["docs/a.cpp", "src/cad/a.cpp"]
    assert runs(repo)["main"]


def test_a_name_with_spaces_and_letters_is_read_as_it_is(repo):
    commit(repo, "docs/a \u00e9.md")
    assert ci_changes.changed_files("main", repo) == ["docs/a \u00e9.md"]


@pytest.mark.parametrize("event", ["push", "workflow_dispatch", ""])
def test_other_events_run_everything(repo, event):
    commit(repo, "docs/d.md")
    assert runs(repo, event=event) == {"main": True, "render": True}


@pytest.mark.parametrize("base", ["", "0" * 40, "no-such-ref"])
def test_no_base_to_compare_with_runs_everything(repo, base):
    commit(repo, "docs/d.md")
    assert runs(repo, base) == {"main": True, "render": True}


def test_no_git_and_no_history_run_everything(tmp_path):
    assert runs(tmp_path) == {"main": True, "render": True}


def test_no_change_runs_everything(repo):
    assert runs(repo) == {"main": True, "render": True}


@pytest.fixture(scope="module")
def sources():
    try:
        return ci_changes.repository()
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"not a git checkout: {e}")


def test_the_lists_fit_the_sources(sources):
    assert ci_changes.check(sources) == []


@pytest.mark.parametrize(
    "path, text, found",
    [
        # src/render starts to use something its list calls irrelevant.
        ("src/render/renderer.cpp", '#include "convex_contact.h"\n', "includes src/clash/convex_contact.h"),
        ("src/render/renderer.cpp", '#include "../fea/fea_model.h"\n', "includes src/fea/fea_model.h"),
        ("src/render/CMakeLists.txt", "set(X ${ADACPP_ROOT}/src/geom2d/geom2d.cpp)\n", "takes src/geom2d/geom2d.cpp"),
        ("src/render/CMakeLists.txt", "include(${ADACPP_ROOT}/cmake/deps_manifold.cmake)\n", "takes cmake/deps_mani"),
        ("src/render/CMakeLists.txt", "add_test(NAME x COMMAND y ${ADACPP_ROOT}/files/my_test.ifc)\n", "takes files/"),
        ("tests/cpp/test_render_scene.cpp", 'auto f = "tests/fixtures/clash/glb_case.glb";\n', "names tests/fixtures"),
        # The other project starts to use something of src/render, or its tests do.
        ("CMakeLists.txt", "add_subdirectory(src/render)\n", "names src/render"),
        (
            "cmake/build_python.cmake",
            "target_include_directories(x PRIVATE third_party/stb)\n",
            "names third_party/stb",
        ),
        ("src/cad/cad_py_wrap.cpp", '#include "camera_controller.h"\n', "includes src/render/camera_controller.h"),
        ("tests/diff/run.sh", "g++ src/render/glb_math.cpp\n", "names src/render"),
        ("tools/test_fea_wasm.mjs", 'readFileSync("src/render/shaders.h");\n', "names src/render"),
    ],
)
def test_a_new_use_across_the_projects_is_found(sources, path, text, found):
    assert path in sources
    wrong = ci_changes.check({**sources, path: sources[path] + "\n" + text})
    assert wrong and all(path in line for line in wrong)
    assert any(found in line for line in wrong)


def test_a_listed_file_that_is_gone_is_found(sources):
    left = {path: text for path, text in sources.items() if path != "tests/cpp/test_ocean.cpp"}
    assert any("tests/cpp/test_ocean.cpp is listed" in line for line in ci_changes.check(left))
