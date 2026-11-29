"""Build the fixed DoE training subset from the M1 SFT data (data/sft_full/train only).

Draws `pairs_per_lp` pairs for en-es and the same number for en-fr (seed from configs/doe.yaml),
uses every pair in both directions, shuffles, writes data/doe_train.jsonl and its sha256.

Usage: uv run python scripts/make_subset.py [--config configs/doe.yaml]
Check:  shasum -a 256 -c results/doe/subset_sha256.txt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from datasets import load_from_disk

from offline_translator.doe import load_doe_config
from offline_translator.subset import build_subset, write_jsonl


def main(config_path: str) -> None:
    cfg = load_doe_config(config_path)
    t0 = time.perf_counter()
    ds = load_from_disk(cfg.source)
    print(f"source {cfg.source}: {len(ds):,} examples")

    examples = build_subset(ds, cfg.pairs_per_lp, cfg.subset_seed)   # validates the result
    digest = write_jsonl(examples, cfg.train_file)

    sha_path = Path(cfg.sha256_file)
    sha_path.parent.mkdir(parents=True, exist_ok=True)
    sha_path.write_text(f"{digest}  {cfg.train_file}\n", encoding="utf-8")   # `shasum -c` format

    print(f"pairs_per_lp={cfg.pairs_per_lp}  seed={cfg.subset_seed}  "
          f"examples={len(examples):,} (= 2 language pairs x 2 directions x {cfg.pairs_per_lp})")
    print(f"wrote {cfg.train_file}")
    print(f"sha256 {digest}")
    print(f"wrote {sha_path}  ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/doe.yaml")
    main(p.parse_args().config)
