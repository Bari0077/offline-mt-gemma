"""Loading the SFT datasets (M1 Arrow folders) and FLORES+ dev.

FLORES+ dev is loaded file by file via `data_files=`, so no other split is ever downloaded,
prepared or read. Keep every other FLORES+ split name out of this package (a test checks it).
"""
from __future__ import annotations

from datasets import Dataset, load_dataset, load_from_disk

from offline_translator.common import FLORES_CODES

FLORES_REPO = "openlanguagedata/flores_plus"
FLORES_REVISION = "e707e62e762a9e2faca3933aa315f4665cc3cd8f"   # the revision M1 used
FLORES_DEV_SIZE = 997


def load_sft_splits(data_dir: str, max_train_samples: int | None = None) -> tuple[Dataset, Dataset]:
    """M1 layout: `<data_dir>/train` and `<data_dir>/validation` saved with `save_to_disk`."""
    train_ds = load_from_disk(f"{data_dir}/train")
    if max_train_samples:
        train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
    val_ds = load_from_disk(f"{data_dir}/validation")
    return train_ds, val_ds


def flores_dev_file(lang: str) -> str:
    """Path of one language's dev file inside the FLORES+ dataset repository."""
    return f"dev/{FLORES_CODES[lang]}.jsonl"


def load_flores_dev_rows(lang: str) -> list[tuple[int, str]]:
    """(id, text) of one language's FLORES+ dev file, sorted by id. Only that file is requested."""
    ds = load_dataset(FLORES_REPO, data_files={"dev": flores_dev_file(lang)},
                      split="dev", revision=FLORES_REVISION).sort("id")
    return list(zip(ds["id"], ds["text"]))


def load_flores_dev(lang: str) -> list[str]:
    """FLORES+ dev sentences for one language, sorted by id so all languages are aligned."""
    return [text for _, text in load_flores_dev_rows(lang)]


def load_flores_dev_set(langs: tuple[str, ...] = ("en", "es", "fr"),
                        expected_size: int = FLORES_DEV_SIZE) -> dict[str, list[str]]:
    """Dev sentences for every language, checked: `expected_size` rows each, identical ids."""
    rows = {lang: load_flores_dev_rows(lang) for lang in langs}
    reference_ids: list[int] | None = None
    for lang, lang_rows in rows.items():
        ids = [i for i, _ in lang_rows]
        if len(ids) != expected_size:
            raise ValueError(f"FLORES+ dev {lang}: {len(ids)} sentences, expected {expected_size}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"FLORES+ dev {lang}: duplicate ids")
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise ValueError(f"FLORES+ dev {lang}: ids not aligned with {langs[0]}")
    return {lang: [text for _, text in lang_rows] for lang, lang_rows in rows.items()}
