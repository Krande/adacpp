"""cmake/source_cache.cmake: build folders share one copy of a fetched repository, and nothing changes without the variable."""

import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODULE = ROOT / "cmake" / "source_cache.cmake"
# The conda package's test run ships tests/ without cmake/. Keyed on pyproject.toml, so that a checkout without the module still fails.
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("checks a file of the repository; a packaged test run has no checkout", allow_module_level=True)
if not (shutil.which("cmake") and shutil.which("git")):
    pytest.skip("needs cmake and git", allow_module_level=True)

PROJECT = """cmake_minimum_required(VERSION 3.24)
project(t NONE)
include("{module}")
include(FetchContent)
adacpp_reuse_source({url} v1 TAG v1)
FetchContent_Declare(dep GIT_REPOSITORY {url} GIT_TAG v1 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(dep)
"""


def git(*args, cwd):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *who, *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def project(tmp_path):
    origin = tmp_path / "dep"
    origin.mkdir()
    (origin / "file.txt").write_text("one")
    git("init", "-q", cwd=origin)
    git("add", ".", cwd=origin)
    git("commit", "-q", "-m", "one", cwd=origin)
    git("tag", "v1", cwd=origin)
    source = tmp_path / "project"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(PROJECT.format(module=MODULE.as_posix(), url=origin.as_uri()))

    def configure(name, cache=None):
        env = {k: v for k, v in os.environ.items() if k != "SOURCE_CACHE_DIR"}
        if cache is not None:
            env["SOURCE_CACHE_DIR"] = str(cache)
        done = subprocess.run(
            ["cmake", "-S", source, "-B", tmp_path / name], env=env, capture_output=True, text=True, check=False
        )
        return done, tmp_path / name / "_deps" / "dep-src" / "file.txt"

    return origin, configure


def test_the_second_build_folder_needs_no_download(project, tmp_path):
    origin, configure = project
    cache = tmp_path / "cache"
    done, fetched = configure("a", cache)
    assert done.returncode == 0, done.stderr
    fetched.write_text("patched in one build folder")
    origin.rename(tmp_path / "away")
    done, fetched = configure("b", cache)
    assert done.returncode == 0, done.stderr
    assert fetched.read_text() == "one"


@pytest.mark.parametrize("cache", [None, "", "relative"])
def test_without_a_folder_it_is_fetched_as_before(project, tmp_path, cache):
    _, configure = project
    done, fetched = configure("a", cache)
    assert done.returncode == 0, done.stderr
    assert fetched.read_text() == "one" and "source cache" not in done.stdout


def test_a_folder_that_cannot_be_used_is_no_reason_to_fail(project, tmp_path):
    _, configure = project
    (tmp_path / "file").write_text("")
    done, fetched = configure("a", tmp_path / "file" / "cache")
    assert done.returncode == 0, done.stderr
    assert fetched.read_text() == "one"
