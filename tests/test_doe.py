from __future__ import annotations

import csv
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from conftest import REPO
from offline_translator.doe import (DESIGN_COLUMNS, format_lr, load_doe_config, make_design,
                                    make_run_id, read_design_csv, write_design_csv)

CONFIG = REPO / "configs" / "doe.yaml"
PINNED_BLOCK_1 = ["b1_lr1e-4_bs16", "b1_lr1e-4_bs32", "b1_lr1e-3_bs16", "b1_lr1e-3_bs64",
                  "b1_lr3e-4_bs16", "b1_lr3e-4_bs64", "b1_lr1e-4_bs64", "b1_lr1e-3_bs32",
                  "b1_lr3e-4_bs32"]


@pytest.fixture
def cfg():
    return load_doe_config(CONFIG)


def test_config_matches_spec(cfg) -> None:
    assert cfg.learning_rates == (1e-4, 3e-4, 1e-3)
    assert cfg.effective_batches == (16, 32, 64)
    assert cfg.blocks == (1, 2, 3, 4, 5)
    assert (cfg.rng_seed, cfg.smoke_seed, cfg.subset_seed) == (2026, 99, 0)
    assert cfg.pairs_per_lp == 3200 and cfg.n_train_examples == 12_800      # chosen after the smoke test
    assert cfg.timeout_min == 120
    assert cfg.source == "data/sft_full/train"
    assert cfg.validation == "data/sft_full/validation"
    assert (cfg.train_file, cfg.sha256_file, cfg.design_csv) == (
        "data/doe_train.jsonl", "results/doe/subset_sha256.txt", "results/doe/design.csv")


def test_lr_written_as_string_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "doe.yaml"
    bad.write_text(CONFIG.read_text().replace("1.0e-4,", "1e-4,"))
    with pytest.raises(ValueError, match="1.0e-4"):
        load_doe_config(bad)


@pytest.mark.parametrize("minutes", [0, -5])
def test_bad_timeout_rejected(cfg, minutes: float) -> None:
    with pytest.raises(ValueError, match="timeout_min"):
        replace(cfg, timeout_min=minutes)


def test_timeout_is_required(tmp_path: Path) -> None:
    bad = tmp_path / "doe.yaml"
    bad.write_text(CONFIG.read_text().replace("timeout_min:", "timeout_minutes:"))
    with pytest.raises(KeyError):
        load_doe_config(bad)


@pytest.mark.parametrize("pairs", [3200, 4000, 4800, 6400, 8000])
def test_candidate_sizes_divisible_by_64(cfg, pairs: int) -> None:
    c = replace(cfg, pairs_per_lp=pairs)
    assert c.n_train_examples % 64 == 0
    for row in make_design(c):
        assert row.run.total_steps * row.run.effective_batch == c.n_train_examples


@pytest.mark.parametrize("pairs", [3000, 4001, 0])
def test_bad_pairs_per_lp_rejected(cfg, pairs: int) -> None:
    with pytest.raises(ValueError):
        replace(cfg, pairs_per_lp=pairs)


def test_design_has_45_rows(cfg) -> None:
    rows = make_design(cfg)
    assert len(rows) == 45
    assert [r.global_order for r in rows] == list(range(1, 46))
    assert len({r.run.run_id for r in rows}) == 45


def test_each_combination_exactly_once_per_block(cfg) -> None:
    rows = make_design(cfg)
    combos = set(product(cfg.learning_rates, cfg.effective_batches))
    for block in cfg.blocks:
        in_block = [r for r in rows if r.run.block == block]
        assert Counter((r.run.lr, r.run.effective_batch) for r in in_block) == Counter(combos)
        assert sorted(r.order_in_block for r in in_block) == list(range(1, 10))


def test_blocks_run_in_order_and_seed_equals_block(cfg) -> None:
    rows = make_design(cfg)
    assert [r.run.block for r in rows] == [b for b in cfg.blocks for _ in range(9)]
    assert all(r.run.seed == r.run.block for r in rows)


@pytest.mark.parametrize("batch,accum,steps", [(16, 4, 800), (32, 8, 400), (64, 16, 200)])
def test_grad_accum_and_total_steps_every_level(cfg, batch: int, accum: int, steps: int) -> None:
    runs = [r.run for r in make_design(cfg) if r.run.effective_batch == batch]
    assert len(runs) == 15
    assert {(r.grad_accum, r.total_steps) for r in runs} == {(accum, steps)}


def test_design_is_deterministic(cfg, tmp_path: Path) -> None:
    write_design_csv(make_design(cfg), tmp_path / "a.csv")
    write_design_csv(make_design(cfg), tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    other = [r.run.run_id for r in make_design(replace(cfg, rng_seed=2027))]
    assert other != [r.run.run_id for r in make_design(cfg)]


def test_order_within_blocks_is_randomised(cfg) -> None:
    rows = make_design(cfg)
    orders = [tuple((r.run.lr, r.run.effective_batch) for r in rows if r.run.block == b)
              for b in cfg.blocks]
    assert len(set(orders)) > 1                         # not the same order in every block
    assert orders[0] != tuple(product(cfg.learning_rates, cfg.effective_batches))


def test_block_1_order_is_pinned(cfg) -> None:
    """Guards against silent changes of the RNG or the algorithm (seed 2026)."""
    block1 = [r.run.run_id for r in make_design(cfg) if r.run.block == 1]
    assert block1 == PINNED_BLOCK_1



def test_run_id_format() -> None:
    assert make_run_id(3, 3e-4, 32) == "b3_lr3e-4_bs32"
    assert make_run_id(1, 1e-3, 64) == "b1_lr1e-3_bs64"
    assert format_lr(1e-4) == "1e-4" and format_lr(2.5e-4) == "2.5e-4" and format_lr(5e-5) == "5e-5"


def test_csv_round_trip(cfg, tmp_path: Path) -> None:
    path = tmp_path / "design.csv"
    rows = make_design(cfg)
    write_design_csv(rows, path)
    with path.open() as f:
        assert next(csv.reader(f)) == DESIGN_COLUMNS
    assert read_design_csv(path, cfg.n_train_examples) == rows


def test_make_design_script(cfg, run_script, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    run_script(REPO / "scripts" / "make_design.py", ["--config", str(CONFIG)])
    assert read_design_csv(tmp_path / cfg.design_csv, cfg.n_train_examples) == make_design(cfg)


def test_fixed_settings_match_code(cfg) -> None:
    from offline_translator.common import MODEL_ID
    from offline_translator.config import LORA_RANK, PER_DEVICE_BATCH, WARMUP_RATIO
    from offline_translator.evaluation import EVAL_BATCH_SIZE, MAX_NEW_TOKENS
    from offline_translator.training import MAX_LENGTH, build_lora_config

    lora = build_lora_config(LORA_RANK)
    assert cfg.fixed == {
        "model_id": MODEL_ID, "lora_rank": LORA_RANK, "lora_alpha": lora.lora_alpha,
        "lora_dropout": lora.lora_dropout, "per_device_batch": PER_DEVICE_BATCH,
        "warmup_ratio": WARMUP_RATIO, "lr_scheduler": "cosine", "epochs": 1,
        "max_length": MAX_LENGTH, "max_new_tokens": MAX_NEW_TOKENS, "eval_batch_size": EVAL_BATCH_SIZE}
