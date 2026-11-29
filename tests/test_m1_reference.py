"""The frozen M1 copies must be byte-identical to the scripts at the M1 commit."""
from __future__ import annotations

import subprocess

import pytest

from conftest import M1_COMMIT, M1_REF, REPO


@pytest.mark.parametrize("name", ["train.py", "run_eval.py", "common.py", "engines.py"])
def test_reference_copy_matches_git(name: str) -> None:
    try:
        original = subprocess.run(["git", "show", f"{M1_COMMIT}:scripts/{name}"], cwd=REPO,
                                  capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history not available")
    assert (M1_REF / name).read_bytes() == original
