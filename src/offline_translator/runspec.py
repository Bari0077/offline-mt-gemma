"""Data passed between the DoE parent and one child process (kept free of heavy imports)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChildSpec:
    """Everything a child needs for one attempt of one run; written to `<attempt_dir>/spec.json`."""

    run_id: str
    mode: str                      # "doe" | "smoke" | "dry_run"
    attempt: int
    lr: float
    effective_batch: int
    seed: int
    block: int
    n_train_examples: int
    train_file: str
    validation: str
    attempt_dir: str               # spec, log, metrics, hyps, temporary adapter
    adapter_dir: str               # final adapter, written only after evaluation succeeded
    metrics_path: str
    spawned_at: float              # time.time() just before the parent started the child
    max_steps: int = -1            # -1 = one full epoch
    logging_steps: int = 25
    dev_limit: int | None = None   # None = full FLORES+ dev
    val_limit: int | None = None   # None = all 1,000 validation examples

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ChildSpec":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class TrainOutcome:
    """What training returns to the child, before evaluation."""

    log_history: list[dict]
    val_loss: float
    global_step: int
    first_step_at: float           # time.time() at the first training step
    train_seconds: float           # first step -> end of training
    val_seconds: float
    adapter_tmp: Path              # adapter saved for evaluation; moved to adapter_dir afterwards
    base_model_revision: str | None
    optimizer: dict
    mps_driver_peak_mb: float | None = None
