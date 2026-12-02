"""Nested stage-F subsets: prefixes, balance, determinism, FLORES dev and validation exclusion."""
from __future__ import annotations

import pytest

from offline_translator.common import normalize
from offline_translator.final_subset import (build_nested, check_sizes, filter_pools, nested_examples,
                                             texts_of, validate_nested)
from offline_translator.subset import pairs_by_language_pair, parse_prompt, write_jsonl

SIZES = [16, 32, 64]


def directed(n_pairs: int = 40) -> list[tuple[str, str, str, str]]:
    out = []
    for other in ("es", "fr"):
        for i in range(n_pairs):
            en, x = f"English {other} sentence {i}.", f"{other.upper()} frase {i}."
            out += [("en", other, en, x), (other, "en", x, en)]
    return out


def no_flores() -> dict[str, set[str]]:
    return {"en": set(), "es": set(), "fr": set()}


def directions(examples) -> list[tuple[str, str]]:
    return [parse_prompt(ex["prompt"][0]["content"])[:2] for ex in examples]


def test_check_sizes() -> None:
    assert check_sizes([16, 32]) == [16, 32]
    for bad in ([], [32, 16], [16, 16], [18], [0]):
        with pytest.raises(ValueError):
            check_sizes(bad)


def test_nested_prefix_balanced_and_deterministic(tmp_path) -> None:
    examples, counts = build_nested(directed(), SIZES, 0, no_flores(), set())
    assert len(examples) == 64
    assert examples == build_nested(directed(), SIZES, 0, no_flores(), set())[0]
    assert examples != build_nested(directed(), SIZES, 1, no_flores(), set())[0]
    previous = 0
    for n in SIZES:                                     # every increment: 4 directions, equal counts
        block = directions(examples[previous:n])
        assert {d: block.count(d) for d in set(block)} == {d: (n - previous) // 4 for d in
                                                         [("en", "es"), ("es", "en"), ("en", "fr"), ("fr", "en")]}
        previous = n
    files = [(tmp_path / f"{n}.jsonl", write_jsonl(examples[:n], tmp_path / f"{n}.jsonl")) for n in SIZES]
    small, mid, large = (p.read_bytes() for p, _ in files)
    assert mid.startswith(small) and large.startswith(mid)
    assert [c.pairs_kept for c in counts] == [40, 40]


def test_smaller_sizes_give_identical_prefix() -> None:
    """Adding a larger size later does not change the smaller subsets (same seed)."""
    a = build_nested(directed(), [16, 32], 0, no_flores(), set())[0]
    b = build_nested(directed(), [16, 32, 64], 0, no_flores(), set())[0]
    assert a == b[:32]


def test_flores_and_validation_overlap_removed_and_counted() -> None:
    flores = {"en": {normalize("English es sentence 0.")}, "es": set(),
              "fr": {normalize("FR frase 1."), normalize("FR frase 2.")}}
    validation = {normalize("ES  frase 3."), normalize("English fr sentence 2."), normalize("English fr sentence 5.")}
    examples, counts = build_nested(directed(), [16, 32, 64], 0, flores, validation)
    by_lp = {c.language_pair: c for c in counts}
    assert (by_lp["en-es"].flores_dev_removed, by_lp["en-es"].validation_removed, by_lp["en-es"].pairs_kept) == (1, 1, 38)
    # fr pair 2 hits both filters: counted once, under FLORES (applied first)
    assert (by_lp["en-fr"].flores_dev_removed, by_lp["en-fr"].validation_removed, by_lp["en-fr"].pairs_kept) == (2, 1, 37)
    excluded = set().union(*flores.values(), validation)
    assert not texts_of([(*parse_prompt(e["prompt"][0]["content"]), e["completion"][0]["content"])
                         for e in examples]) & excluded


def test_one_directional_pairs_are_not_used() -> None:
    data = directed()
    data = [d for d in data if not (d[0] == "es" and d[2] == "ES frase 7.")]   # drop es->en of pair 7
    pools, counts = filter_pools(*pairs_by_language_pair(data), no_flores(), set())
    assert counts[0].pairs_in_source == 39 and len(pools["en-es"]) == 39
    assert all(x != "ES frase 7." for _, x in pools["en-es"])


def test_too_few_pairs() -> None:
    pools, _ = filter_pools(*pairs_by_language_pair(directed(10)), no_flores(), set())
    with pytest.raises(ValueError, match="only 10 pairs"):
        nested_examples(pools, [16, 64], 0)


def test_validate_nested_rejects_excluded_text() -> None:
    examples, _ = build_nested(directed(), SIZES, 0, no_flores(), set())
    source = parse_prompt(examples[5]["prompt"][0]["content"])[2]
    with pytest.raises(ValueError, match="excluded text"):
        validate_nested(examples, SIZES, {normalize(source)})
    with pytest.raises(ValueError):
        validate_nested(examples[:-1], SIZES, set())
