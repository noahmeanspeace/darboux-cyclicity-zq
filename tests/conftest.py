import runpy
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def verifier():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "verify.py"))
