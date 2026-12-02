"""FLORES+ devtest stays sealed: the package and the DoE scripts never mention it."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from conftest import REPO, SCRIPTS

DOE_SCRIPTS = ["make_subset.py", "make_design.py", "run_doe.py", "eval_baselines.py",
               "make_fake_results.py", "analyze_doe.py", "make_final_subsets.py", "run_final.py"]
FORBIDDEN = "dev" + "test"           # split so this file does not match itself


def guarded_files() -> list[Path]:
    files = sorted((REPO / "src" / "offline_translator").rglob("*.py"))
    files += [SCRIPTS / name for name in DOE_SCRIPTS if (SCRIPTS / name).exists()]
    return files


@pytest.mark.parametrize("path", guarded_files(), ids=lambda p: p.name)
def test_no_devtest_string(path: Path) -> None:
    assert FORBIDDEN not in path.read_text(encoding="utf-8").lower()


@pytest.mark.parametrize("path", guarded_files(), ids=lambda p: p.name)
def test_no_import_from_run_eval(path: Path) -> None:
    imports = re.findall(r"^\s*(?:from|import)\s+[\w.]*run_eval", path.read_text(encoding="utf-8"), re.M)
    assert imports == []
