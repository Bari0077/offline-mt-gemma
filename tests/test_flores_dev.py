"""Dev-only FLORES+ loader: requests only dev files, checks 997 sentences and aligned ids."""
from __future__ import annotations

import pytest

from offline_translator import data


class FakeDs:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def sort(self, key: str) -> "FakeDs":
        return FakeDs(sorted(self.rows, key=lambda r: r[key]))

    def __getitem__(self, key: str) -> list:
        return [r[key] for r in self.rows]


def install(monkeypatch, sizes=None, shift=None) -> list[dict]:
    calls: list[dict] = []

    def fake_load_dataset(repo, **kwargs):
        calls.append({"repo": repo, **kwargs})
        (path,) = kwargs["data_files"].values()
        code = path.split("/")[1].removesuffix(".jsonl")
        n = (sizes or {}).get(code, data.FLORES_DEV_SIZE)
        offset = (shift or {}).get(code, 0)
        return FakeDs([{"id": i + offset, "text": f"{code} {i}"} for i in reversed(range(n))])

    monkeypatch.setattr(data, "load_dataset", fake_load_dataset)
    return calls


def test_loads_three_dev_files_only(monkeypatch) -> None:
    calls = install(monkeypatch)
    dev = data.load_flores_dev_set()
    assert [c["data_files"] for c in calls] == [{"dev": "dev/eng_Latn.jsonl"},
                                                {"dev": "dev/spa_Latn.jsonl"},
                                                {"dev": "dev/fra_Latn.jsonl"}]
    assert all(c["repo"] == data.FLORES_REPO and c["split"] == "dev"
               and c["revision"] == data.FLORES_REVISION for c in calls)
    assert {k: len(v) for k, v in dev.items()} == {"en": 997, "es": 997, "fr": 997}
    assert dev["en"][:2] == ["eng_Latn 0", "eng_Latn 1"]          # sorted by id
    assert dev["fr"][996] == "fra_Latn 996"


def test_wrong_size_rejected(monkeypatch) -> None:
    install(monkeypatch, sizes={"spa_Latn": 996})
    with pytest.raises(ValueError, match="996 sentences"):
        data.load_flores_dev_set()


def test_misaligned_ids_rejected(monkeypatch) -> None:
    install(monkeypatch, shift={"fra_Latn": 1})
    with pytest.raises(ValueError, match="not aligned"):
        data.load_flores_dev_set()
