"""Configuration dataclasses: M1-style training settings and one DoE run."""
from __future__ import annotations

import math
from dataclasses import dataclass

PER_DEVICE_BATCH = 4          # DoE: effective batch = 4 x gradient accumulation
WARMUP_RATIO = 0.10           # DoE: warm-up = 10 % of the optimiser steps
LORA_RANK = 16                # alpha = 2 x rank, dropout 0.05 (training.build_lora_config)


@dataclass(frozen=True)
class TrainSettings:
    """Everything `training.train` needs. Defaults = the M1 `scripts/train.py` CLI defaults."""

    data_dir: str = "data/sft_50k"
    out_dir: str = "runs/pilot_50k"
    epochs: float = 1.0
    max_steps: int = -1                       # -1 = use epochs
    max_train_samples: int | None = None
    batch_size: int = 16                      # per device
    grad_accum: int = 2
    lr: float = 1e-4
    warmup_steps: int | float = 200           # int >= 1 = steps; float in [0, 1) = ratio of total steps
    rank: int = 16
    eval_steps: int = 1000
    seed: int = 42
    bf16: bool = False
    resume: bool = False
    eval_during_training: bool = True         # M1: evaluate (and save) every eval_steps
    save_checkpoints: bool = True
    report_to: str = "mlflow"                # DoE child: "none" (the parent logs to MLflow)
    logging_steps: int = 25

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError("batch_size and grad_accum must be >= 1")
        if self.warmup_steps < 0:
            raise ValueError(f"invalid warmup_steps: {self.warmup_steps}")

    @property
    def effective_batch(self) -> int:
        return self.batch_size * self.grad_accum


def grad_accum_for(effective_batch: int, per_device_batch: int = PER_DEVICE_BATCH) -> int:
    """Gradient-accumulation steps that give `effective_batch` with `per_device_batch`."""
    if effective_batch < per_device_batch or effective_batch % per_device_batch:
        raise ValueError(f"effective batch {effective_batch} is not a multiple of {per_device_batch}")
    return effective_batch // per_device_batch


@dataclass(frozen=True)
class RunConfig:
    """One run of the DoE (one row of design.csv)."""

    run_id: str
    lr: float
    effective_batch: int
    seed: int
    block: int
    n_train_examples: int

    def __post_init__(self) -> None:
        grad_accum_for(self.effective_batch)                      # validates the batch
        if self.n_train_examples <= 0 or self.n_train_examples % self.effective_batch:
            raise ValueError(f"n_train_examples {self.n_train_examples} is not a multiple of "
                             f"effective batch {self.effective_batch}")

    @property
    def per_device_batch(self) -> int:
        return PER_DEVICE_BATCH

    @property
    def grad_accum(self) -> int:
        return grad_accum_for(self.effective_batch)

    @property
    def total_steps(self) -> int:
        """Optimiser steps for one epoch over the subset."""
        return self.n_train_examples // self.effective_batch

    @property
    def warmup_steps(self) -> int:
        """Same rule as transformers for a float `warmup_steps`: ceil(ratio * total_steps)."""
        return math.ceil(WARMUP_RATIO * self.total_steps)
