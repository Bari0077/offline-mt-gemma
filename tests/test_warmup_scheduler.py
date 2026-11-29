"""The real transformers scheduler gives 10 % warm-up for `warmup_steps=0.1` (tiny dummy model, CPU)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import Trainer
from trl import SFTConfig

from offline_translator.config import WARMUP_RATIO, RunConfig


@pytest.mark.parametrize("batch,total,expected", [(16, 1000, 100), (32, 500, 50), (64, 250, 25)])
def test_scheduler_warmup_steps(tmp_path: Path, batch: int, total: int, expected: int) -> None:
    cfg = RunConfig(run_id="x", lr=1e-3, effective_batch=batch, seed=1, block=1,
                    n_train_examples=16_000)
    assert cfg.total_steps == total

    args = SFTConfig(output_dir=str(tmp_path), learning_rate=1e-3, lr_scheduler_type="cosine",
                     warmup_steps=WARMUP_RATIO, report_to="none", use_cpu=True)
    trainer = Trainer(model=torch.nn.Linear(2, 2), args=args)
    trainer.create_optimizer_and_scheduler(num_training_steps=total)

    factor = trainer.lr_scheduler.lr_lambdas[0]          # multiplier of the peak learning rate
    first_peak = next(k for k in range(total) if factor(k) >= 1.0)
    assert first_peak == expected == cfg.warmup_steps
    assert all(factor(k) < 1.0 for k in range(expected))
    assert factor(total) == pytest.approx(0.0, abs=1e-9)  # cosine ends at zero
