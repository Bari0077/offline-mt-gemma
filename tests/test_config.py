from __future__ import annotations

import dataclasses

import pytest

from offline_translator.config import (PER_DEVICE_BATCH, RunConfig, TrainSettings,
                                       grad_accum_for)

CANDIDATE_SIZES = [12_800, 16_000, 19_200, 25_600, 32_000]
BATCHES = {16: 4, 32: 8, 64: 16}


def make(batch: int, n: int = 16_000) -> RunConfig:
    return RunConfig(run_id="b1_lr1e-3_bs16", lr=1e-3, effective_batch=batch, seed=1, block=1,
                     n_train_examples=n)


@pytest.mark.parametrize("batch,accum", BATCHES.items())
def test_grad_accum(batch: int, accum: int) -> None:
    assert make(batch).grad_accum == accum
    assert make(batch).per_device_batch * accum == batch == PER_DEVICE_BATCH * accum


@pytest.mark.parametrize("n", CANDIDATE_SIZES)
@pytest.mark.parametrize("batch", BATCHES)
def test_total_steps_all_sizes(n: int, batch: int) -> None:
    cfg = make(batch, n)
    assert cfg.total_steps == n // batch
    assert cfg.total_steps * batch == n          # no partial last step


def test_total_steps_at_16000() -> None:
    assert [make(b).total_steps for b in (16, 32, 64)] == [1000, 500, 250]


@pytest.mark.parametrize("n", CANDIDATE_SIZES)
def test_candidate_sizes_divisible_by_64(n: int) -> None:
    assert n % 64 == 0


def test_warmup_steps_ten_percent() -> None:
    assert [make(b).warmup_steps for b in (16, 32, 64)] == [100, 50, 25]


def test_invalid_values_rejected() -> None:
    with pytest.raises(ValueError):
        make(26)                          # not a multiple of 4
    with pytest.raises(ValueError):
        make(64, n=12_000)                # 12,000 / 64 is not whole
    with pytest.raises(ValueError):
        grad_accum_for(2)


def test_run_config_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        make(16).lr = 1.0  # type: ignore[misc]


def test_train_settings_defaults_are_m1_cli_defaults() -> None:
    s = TrainSettings()
    assert (s.batch_size, s.grad_accum, s.effective_batch) == (16, 2, 32)
    assert (s.lr, s.warmup_steps, s.eval_steps, s.seed, s.rank) == (1e-4, 200, 1000, 42, 16)
    assert s.eval_during_training and s.save_checkpoints
