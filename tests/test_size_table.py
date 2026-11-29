from __future__ import annotations

import pytest

from offline_translator.doe import CANDIDATE_SIZES, format_size_table, predict_sizes, size_basis

SMOKE = [
    # bs16: 600 s / (1000 x 16) = 0.0375 s per example (slowest)
    {"run_id": "smoke_lr1e-3_bs16", "status": "ok", "train_seconds": "600", "total_steps": "1000",
     "effective_batch": "16", "load_seconds": "40", "val_seconds": "60", "eval_seconds": "500"},
    # bs64: 480 s / (250 x 64) = 0.03 s per example
    {"run_id": "smoke_lr1e-3_bs64", "status": "ok", "train_seconds": "480", "total_steps": "250",
     "effective_batch": "64", "load_seconds": "50", "val_seconds": "55", "eval_seconds": "520"},
]


def test_basis_uses_slowest_run_and_largest_overheads() -> None:
    b = size_basis(SMOKE)
    assert b.slowest_run == "smoke_lr1e-3_bs16"
    assert b.seconds_per_example == pytest.approx(0.0375)
    assert b.load_seconds == 50 and b.eval_seconds == 575


def test_predictions() -> None:
    preds = {p.n_examples: p for p in predict_sizes(size_basis(SMOKE))}
    assert list(preds) == list(CANDIDATE_SIZES)
    # 16,000: 50 + 575 + 0.0375 * 16,000 = 1,225 s
    assert preds[16_000].minutes_per_run == pytest.approx(1225 / 60)
    assert preds[16_000].hours_total == pytest.approx(45 * 1225 / 3600)
    assert preds[12_800].minutes_per_run == pytest.approx((625 + 480) / 60)
    assert preds[32_000].pairs_per_lp == 8000 and preds[12_800].pairs_per_lp == 3200


def test_failed_smoke_runs_ignored_and_none_ok_rejected() -> None:
    rows = SMOKE + [{**SMOKE[0], "run_id": "x", "status": "failed", "train_seconds": "99999"}]
    assert size_basis(rows).slowest_run == "smoke_lr1e-3_bs16"
    with pytest.raises(ValueError):
        size_basis([{**SMOKE[0], "status": "failed"}])


def test_table_lists_every_candidate_and_does_not_choose() -> None:
    text = format_size_table(size_basis(SMOKE), predict_sizes(size_basis(SMOKE)))
    for n in ("12,800", "16,000", "19,200", "25,600", "32,000"):
        assert n in text
    assert "20.4" in text and "15.3" in text and "You decide" in text
