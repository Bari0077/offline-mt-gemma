"""DoE subset built from a small fake M1 SFT dataset made with the real M1 formatting code."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from datasets import Dataset, concatenate_datasets

from conftest import REPO, SCRIPTS
from offline_translator.doe import load_doe_config
from offline_translator.subset import (build_subset, expand_and_shuffle, parse_prompt, sha256_file,
                                       validate_subset)

N_SOURCE_PAIRS = 40          # per language pair in the fake source


@pytest.fixture
def m1_prepare(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.delitem(sys.modules, "common", raising=False)
    spec = importlib.util.spec_from_file_location("prepare_data", SCRIPTS / "prepare_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_sft_full(m1_prepare) -> Dataset:
    """Like data/sft_full/train: M1 `to_sft` for both language pairs, concatenated and shuffled."""
    parts = []
    for lp in ("en-es", "en-fr"):
        other = lp.split("-")[1]
        df = pd.DataFrame({"en": [f"English sentence {i} for {lp}." for i in range(N_SOURCE_PAIRS)],
                           other: [f"{other.upper()} frase {i}." for i in range(N_SOURCE_PAIRS)]})
        parts.append(m1_prepare.to_sft(df, lp))
    return concatenate_datasets(parts).shuffle(seed=42)


def directed(examples):
    return [(*parse_prompt(e["prompt"][0]["content"]), e["completion"][0]["content"]) for e in examples]


def test_parse_prompt_round_trip() -> None:
    from offline_translator.common import build_prompt
    text = "Line one.\n\nLine two: «quoted»"
    assert parse_prompt(build_prompt(text, "fr", "en")) == ("fr", "en", text)
    with pytest.raises(ValueError):
        parse_prompt("Summarise this text.")


def test_subset_sizes_and_balance(fake_sft_full: Dataset) -> None:
    examples = build_subset(fake_sft_full, pairs_per_lp=16, seed=0)
    assert len(examples) == 64 and len(examples) % 64 == 0
    counts: dict[tuple[str, str], int] = {}
    for src, tgt, _, _ in directed(examples):
        counts[(src, tgt)] = counts.get((src, tgt), 0) + 1
    assert counts == {("en", "es"): 16, ("es", "en"): 16, ("en", "fr"): 16, ("fr", "en"): 16}


def test_every_pair_in_both_directions_and_from_source(fake_sft_full: Dataset) -> None:
    examples = build_subset(fake_sft_full, pairs_per_lp=16, seed=0)
    rows = directed(examples)
    fwd = {(s, t, a, b) for s, t, a, b in rows if s == "en"}
    bwd = {(t, s, b, a) for s, t, a, b in rows if t == "en"}
    assert fwd == bwd
    source = set(directed(fake_sft_full.to_list()))
    assert set(rows) <= source                    # nothing invented, texts unchanged


def test_format_matches_m1(fake_sft_full: Dataset, m1_prepare) -> None:
    ex = build_subset(fake_sft_full, pairs_per_lp=16, seed=0)[0]
    src, tgt, source, target = directed([ex])[0]
    assert ex == m1_prepare._format({"source": source, "target": target,
                                     "src_lang": src, "tgt_lang": tgt})


def test_deterministic_and_seed_dependent(fake_sft_full: Dataset) -> None:
    a = build_subset(fake_sft_full, 16, seed=0)
    assert a == build_subset(fake_sft_full, 16, seed=0)
    assert a == build_subset(fake_sft_full.shuffle(seed=7), 16, seed=0)   # file order irrelevant
    assert a != build_subset(fake_sft_full, 16, seed=1)


def test_directions_are_mixed(fake_sft_full: Dataset) -> None:
    first_half = directed(build_subset(fake_sft_full, 16, seed=0))[:32]
    assert len({(s, t) for s, t, _, _ in first_half}) == 4


def test_too_few_pairs_rejected(fake_sft_full: Dataset) -> None:
    with pytest.raises(ValueError, match="only 40 pairs"):
        build_subset(fake_sft_full, pairs_per_lp=48, seed=0)


def test_missing_reverse_direction_rejected(fake_sft_full: Dataset) -> None:
    no_es_en = fake_sft_full.filter(lambda e: not e["prompt"][0]["content"].startswith(
        "Translate the following text from Spanish"))
    with pytest.raises(ValueError, match="no X->en example"):
        build_subset(no_es_en, pairs_per_lp=16, seed=0)


def test_validate_subset_catches_errors() -> None:
    chosen = {"en-es": [(f"e{i}", f"s{i}") for i in range(16)],
              "en-fr": [(f"e{i}", f"f{i}") for i in range(16)]}
    good = expand_and_shuffle(chosen, seed=0)
    validate_subset(good, 16)
    with pytest.raises(ValueError):
        validate_subset(good[1:], 16)                                       # one direction missing
    unbalanced = expand_and_shuffle({"en-es": chosen["en-es"] + [("x", "y")],
                                     "en-fr": chosen["en-fr"][:15] + [("e0", "f0")]}, seed=0)
    with pytest.raises(ValueError):
        validate_subset(unbalanced, 16)


def test_make_subset_script(fake_sft_full: Dataset, run_script, monkeypatch, tmp_path: Path) -> None:
    fake_sft_full.save_to_disk(str(tmp_path / "data" / "sft_full" / "train"))
    config = tmp_path / "doe.yaml"
    config.write_text((REPO / "configs" / "doe.yaml").read_text()
                      .replace("pairs_per_lp: 4000", "pairs_per_lp: 16"))
    monkeypatch.chdir(tmp_path)
    run_script(SCRIPTS / "make_subset.py", ["--config", str(config)])

    cfg = load_doe_config(config)
    lines = (tmp_path / cfg.train_file).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 64
    validate_subset([json.loads(line) for line in lines], 16)
    digest, name = (tmp_path / cfg.sha256_file).read_text().split()
    assert name == cfg.train_file and digest == sha256_file(tmp_path / cfg.train_file)


@pytest.mark.parametrize("name", ["src/offline_translator/subset.py", "scripts/make_subset.py"])
def test_subset_code_never_mentions_flores(name: str) -> None:
    assert "flores" not in (REPO / name).read_text(encoding="utf-8").lower()
