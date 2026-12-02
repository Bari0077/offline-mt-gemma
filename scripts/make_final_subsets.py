"""Build the nested stage-F training subsets (data/final/train_<n>.jsonl) and their sha256.

Source: data/sft_full/train (M1-cleaned and FLORES+-decontaminated, as for scripts/make_subset.py).
Removes pairs overlapping FLORES+ dev (loaded dev files only) and the 1,000 M1 validation examples,
counts both separately, then samples nested, balanced subsets (see offline_translator.final_subset).
No model is loaded.

Usage: uv run python scripts/make_final_subsets.py [--config configs/final.yaml]
Check:  shasum -a 256 -c results/final/subset_sha256.txt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from datasets import load_from_disk

from offline_translator.common import normalize
from offline_translator.data import load_flores_dev_set
from offline_translator.final import load_final_config
from offline_translator.final_subset import build_nested, texts_of, write_filter_counts
from offline_translator.subset import extract_directed_examples, write_jsonl


def main(config_path: str) -> None:
    cfg = load_final_config(config_path)
    t0 = time.perf_counter()
    ds = load_from_disk(cfg.source)
    print(f"source {cfg.source}: {len(ds):,} examples")
    directed = extract_directed_examples(ds)
    validation = texts_of(extract_directed_examples(load_from_disk(cfg.validation)))
    print(f"validation {cfg.validation}: {len(validation):,} distinct normalised texts")
    flores = {lang: {normalize(t) for t in texts} for lang, texts in load_flores_dev_set().items()}
    print("FLORES+ dev: " + ", ".join(f"{lang} {len(t):,}" for lang, t in flores.items()))

    examples, counts = build_nested(directed, list(cfg.sizes), cfg.subset_seed, flores, validation)

    lines, previous = [], b""
    for n in cfg.sizes:
        path = cfg.train_file(n)
        digest = write_jsonl(examples[:n], path)
        data = path.read_bytes()
        if not data.startswith(previous):
            raise RuntimeError(f"{path} does not start with the previous subset")
        previous = data
        lines.append(f"{digest}  {path}")
        print(f"wrote {path}  ({n:,} examples)  sha256 {digest}")
    sha_path = Path(cfg.sha256_file)
    sha_path.parent.mkdir(parents=True, exist_ok=True)
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8")       # `shasum -c` format
    write_filter_counts(counts, cfg.filter_counts)

    print("\nPairs removed before sampling (pairs present in both directions):")
    print(f"{'pair':<6} {'in source':>10} {'FLORES dev':>11} {'validation':>11} {'kept':>10}")
    for c in counts:
        print(f"{c.language_pair:<6} {c.pairs_in_source:>10,} {c.flores_dev_removed:>11,} "
              f"{c.validation_removed:>11,} {c.pairs_kept:>10,}")
    print(f"\nwrote {sha_path} and {cfg.filter_counts}  ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/final.yaml")
    main(p.parse_args().config)
