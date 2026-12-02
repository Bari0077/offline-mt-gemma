"""Nested training subsets for the stage-F learning curve, built from the M1 SFT data.

Same source and pair extraction as `subset.py` (`data/sft_full/train`, cleaned and decontaminated
against FLORES+ in M1). Before sampling, two exclusion filters are applied and counted separately:

1. FLORES+ dev: a pair is removed if its normalised English text equals a normalised FLORES+ dev
   English sentence (the M1 criterion) or its other-language text equals a FLORES+ dev sentence of
   that language. Expected to remove nothing, because M1 already filtered the data.
2. Validation: a pair is removed if either side equals (normalised) any text of the 1,000 M1
   validation examples, so the final subsets are disjoint from the validation-loss set.

Sampling: per language pair, one seeded permutation of the sorted pool; the first n/4 pairs form
the subset of n examples. Examples are written block by block (the first subset, then each
increment), every block holds both directions of its pairs and is shuffled on its own, so each
smaller subset file is a byte prefix of the next larger one and every block is balanced.
"""
from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from offline_translator.common import OPUS_PAIRS, normalize
from offline_translator.subset import (Example, Pair, expand_and_shuffle, pairs_by_language_pair,
                                       parse_prompt, validate_subset)

N_DIRECTIONS = 4
FILTER_COLUMNS = ["language_pair", "pairs_in_source", "flores_dev_removed", "validation_removed",
                  "pairs_kept"]


@dataclass(frozen=True)
class FilterCounts:
    language_pair: str
    pairs_in_source: int           # pairs present in both directions in the source
    flores_dev_removed: int
    validation_removed: int        # counted after the FLORES filter
    pairs_kept: int


def check_sizes(sizes: Iterable[int]) -> list[int]:
    """Strictly increasing sizes, each a multiple of 4 (equal pairs for both directions of 2 pairs)."""
    sizes = list(sizes)
    if not sizes or sizes != sorted(set(sizes)):
        raise ValueError(f"sizes must be strictly increasing and non-empty: {sizes}")
    for n in sizes:
        if n <= 0 or n % N_DIRECTIONS:
            raise ValueError(f"size {n} is not a positive multiple of {N_DIRECTIONS}")
    return sizes


def texts_of(examples: Iterable[tuple[str, str, str, str]]) -> set[str]:
    """Normalised source and target texts of directed examples (src, tgt, source, target)."""
    out: set[str] = set()
    for _, _, source, target in examples:
        out.add(normalize(source))
        out.add(normalize(target))
    return out


def filter_pools(forward: dict[str, set[Pair]], backward: dict[str, set[Pair]],
                 flores_dev: dict[str, set[str]], validation_texts: set[str]
                 ) -> tuple[dict[str, list[Pair]], list[FilterCounts]]:
    """Pairs present in both directions, minus FLORES+ dev and validation overlap (sorted pools)."""
    pools: dict[str, list[Pair]] = {}
    counts: list[FilterCounts] = []
    for lp in OPUS_PAIRS:
        other = lp.split("-")[1]
        both = forward[lp] & backward[lp]
        after_flores = {(en, x) for en, x in both
                        if normalize(en) not in flores_dev["en"] and normalize(x) not in flores_dev[other]}
        kept = {(en, x) for en, x in after_flores
                if normalize(en) not in validation_texts and normalize(x) not in validation_texts}
        pools[lp] = sorted(kept)
        counts.append(FilterCounts(lp, len(both), len(both) - len(after_flores),
                                   len(after_flores) - len(kept), len(kept)))
    return pools, counts


def nested_examples(pools: dict[str, list[Pair]], sizes: list[int], seed: int) -> list[Example]:
    """Examples of the largest subset, ordered so that `result[:n]` is the subset of size n."""
    sizes = check_sizes(sizes)
    rng = np.random.default_rng(seed)
    max_pairs = sizes[-1] // N_DIRECTIONS
    order: dict[str, list[Pair]] = {}
    for lp in OPUS_PAIRS:
        pool = sorted(pools[lp])
        if len(pool) < max_pairs:
            raise ValueError(f"{lp}: only {len(pool)} pairs after filtering, {max_pairs} requested")
        order[lp] = [pool[int(i)] for i in rng.permutation(len(pool))[:max_pairs]]

    examples: list[Example] = []
    previous = 0
    for n in sizes:
        lo, hi = previous // N_DIRECTIONS, n // N_DIRECTIONS
        block = {lp: order[lp][lo:hi] for lp in OPUS_PAIRS}
        examples += expand_and_shuffle(block, int(rng.integers(2**32)))
        previous = n
    return examples


def validate_nested(examples: list[Example], sizes: list[int], excluded_texts: set[str]) -> None:
    """Every subset and every increment balanced with both directions; no excluded text anywhere."""
    sizes = check_sizes(sizes)
    if len(examples) != sizes[-1]:
        raise ValueError(f"{len(examples)} examples, expected {sizes[-1]}")
    previous = 0
    for n in sizes:
        validate_subset(examples[:n], n // N_DIRECTIONS)
        validate_subset(examples[previous:n], (n - previous) // N_DIRECTIONS)
        previous = n
    for ex in examples:
        for text in (parse_prompt(ex["prompt"][0]["content"])[2], ex["completion"][0]["content"]):
            if normalize(text) in excluded_texts:
                raise ValueError(f"excluded text in the subset: {text[:80]!r}")


def build_nested(directed: list[tuple[str, str, str, str]], sizes: list[int], seed: int,
                 flores_dev: dict[str, set[str]], validation_texts: set[str]
                 ) -> tuple[list[Example], list[FilterCounts]]:
    """`directed` = (src, tgt, source, target) of the source (`subset.extract_directed_examples`)."""
    forward, backward = pairs_by_language_pair(directed)
    pools, counts = filter_pools(forward, backward, flores_dev, validation_texts)
    examples = nested_examples(pools, sizes, seed)
    validate_nested(examples, sizes, set().union(*flores_dev.values(), validation_texts))
    return examples, counts


def train_file(train_dir: str | Path, n: int) -> Path:
    return Path(train_dir) / f"train_{n}.jsonl"


def write_filter_counts(counts: list[FilterCounts], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FILTER_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(c) for c in counts)

