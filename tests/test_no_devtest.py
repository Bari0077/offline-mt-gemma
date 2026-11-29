"""FLORES+ devtest stays sealed: the package and the DoE scripts never mention it."""
from __future__ import annotations

from pathlib import Path

import pytest

from conftest import REPO, SCRIPTS
from offline_translator import data

DOE_SCRIPTS = ["make_subset.py", "make_design.py", "run_doe.py", "eval_baselines.py",
               "make_fake_results.py", "analyze_doe.py"]
FORBIDDEN = "dev" + "test"           # split so this file does not match itself


def guarded_files() -> list[Path]:
    files = sorted((REPO / "src" / "offline_translator").rglob("*.py"))
    files += [SCRIPTS / name for name in DOE_SCRIPTS if (SCRIPTS / name).exists()]
    return files


@pytest.mark.parametrize("path", guarded_files(), ids=lambda p: p.name)
def test_no_devtest_string(path: Path) -> None:
    assert FORBIDDEN not in path.read_text(encoding="utf-8").lower()


def test_flores_loader_requests_dev_files_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []

    class FakeDs:
        def sort(self, key: str) -> "FakeDs":
            assert key == "id"
            return self

        def __getitem__(self, key: str) -> list[str]:
            return ["b", "a"]

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeDs()

    monkeypatch.setattr(data, "load_dataset", fake_load_dataset)
    assert data.load_flores_dev("fr") == ["b", "a"]
    (args, kwargs), = calls
    assert args == (data.FLORES_REPO,)
    assert kwargs["data_files"] == {"dev": "dev/fra_Latn.jsonl"}
    assert kwargs["split"] == "dev"
    assert kwargs["revision"] == data.FLORES_REVISION
