"""FLORES+ devtest stays sealed: only the stage-G devtest evaluation may mention it.

Allowed: `src/offline_translator/devtest_eval.py` and `scripts/eval_devtest.py` (reporting only).
M1 legacy scripts `prepare_data.py` (decontamination) and `run_eval.py` keep their M1 behaviour.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from conftest import REPO, SCRIPTS

FORBIDDEN = "dev" + "test"           # split so this file does not match itself
DEVTEST_MODULE = REPO / "src" / "offline_translator" / f"{FORBIDDEN}_eval.py"
DEVTEST_SCRIPT = SCRIPTS / f"eval_{FORBIDDEN}.py"
ALLOWED = {DEVTEST_MODULE, DEVTEST_SCRIPT}
M1_LEGACY = {SCRIPTS / "prepare_data.py", SCRIPTS / "run_eval.py"}


def all_code() -> list[Path]:
    return sorted([*(REPO / "src" / "offline_translator").rglob("*.py"), *SCRIPTS.glob("*.py")])


def guarded_files() -> list[Path]:
    return [p for p in all_code() if p not in ALLOWED | M1_LEGACY]


def test_allowed_files_exist() -> None:
    assert DEVTEST_MODULE.is_file() and DEVTEST_SCRIPT.is_file()


@pytest.mark.parametrize("path", guarded_files(), ids=lambda p: p.name)
def test_no_devtest_string(path: Path) -> None:
    assert FORBIDDEN not in path.read_text(encoding="utf-8").lower()


@pytest.mark.parametrize("path", guarded_files(), ids=lambda p: p.name)
def test_no_import_from_run_eval(path: Path) -> None:
    imports = re.findall(r"^\s*(?:from|import)\s+[\w.]*run_eval", path.read_text(encoding="utf-8"), re.M)
    assert imports == []


def test_only_the_script_imports_the_devtest_module() -> None:
    importers = [p for p in all_code() if f"{FORBIDDEN}_eval import" in p.read_text(encoding="utf-8")
                 or f"import offline_translator.{FORBIDDEN}_eval" in p.read_text(encoding="utf-8")]
    assert importers == [DEVTEST_SCRIPT]


def test_devtest_outputs_are_gitignored() -> None:
    lines = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"results/{FORBIDDEN}/hyps/" in lines
