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


def load_flores_dev(lang: str) -> list[str]:
    """FLORES+ dev sentences for one language, sorted by id so all languages are aligned."""
    ds = load_dataset(FLORES_REPO, data_files={"dev": flores_dev_file(lang)},
                      split="dev", revision=FLORES_REVISION).sort("id")
    return list(ds["text"])
