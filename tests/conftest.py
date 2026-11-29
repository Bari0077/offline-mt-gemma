"""Shared helpers. Tests never load real models or download data."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
M1_REF = REPO / "tests" / "m1_reference"
M1_COMMIT = "9b6089d"


@pytest.fixture
def run_script(monkeypatch: pytest.MonkeyPatch):
    """Run a CLI script as `__main__` with the given argv, as `python <script> ...` would."""

    def _run(path: Path, argv: list[str], modules: dict[str, ModuleType] | None = None) -> None:
        # `common` / `engines` resolve to the script's own folder, as with `python scripts/x.py`,
        # unless a fake module is given for that name.
        for name in ("common", "engines"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        for name, module in (modules or {}).items():
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.syspath_prepend(str(path.parent))
        monkeypatch.setattr(sys, "argv", [str(path), *argv])
        try:
            runpy.run_path(str(path), run_name="__main__")
        finally:
            for name in ("common", "engines"):
                sys.modules.pop(name, None)

    return _run
