import pathlib

import pytest


@pytest.fixture
def root_dir():
    return pathlib.Path(__file__).parent.parent.parent


@pytest.fixture
def files_dir(root_dir):
    return root_dir / "files"


def pytest_configure(config):
    # Registered here, not in pyproject.toml: the package test runs on a copy of tests/ alone.
    config.addinivalue_line(
        "markers",
        "scaling: compares timings of two runs as a ratio (deselect with -m 'not scaling' on a machine too noisy for it)",
    )
