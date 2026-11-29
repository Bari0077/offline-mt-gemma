"""DoE configuration (`configs/doe.yaml`) and the 3x3 factorial design with blocks."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from offline_translator.config import RunConfig
from offline_translator.evaluation import SCORE_COLUMNS

N_DIRECTIONS = 4                    # en->es, es->en, en->fr, fr->en
DESIGN_COLUMNS = ["run_id", "block", "order_in_block", "global_order", "lr", "effective_batch",
                  "grad_accum", "seed"]


@dataclass(frozen=True)
class DoeConfig:
    learning_rates: tuple[float, ...]
    effective_batches: tuple[int, ...]
    blocks: tuple[int, ...]
    rng_seed: int
    smoke_seed: int
    source: str
    validation: str
    pairs_per_lp: int
    subset_seed: int
    train_file: str
    sha256_file: str
    design_csv: str
    timeout_min: float
    fixed: dict[str, Any]

    def __post_init__(self) -> None:
        if self.pairs_per_lp <= 0 or self.pairs_per_lp % 16:
            raise ValueError(f"pairs_per_lp {self.pairs_per_lp} must be a positive multiple of 16 "
                             "(so that 4 x pairs_per_lp is divisible by 64)")
        for name in ("learning_rates", "effective_batches", "blocks"):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be non-empty and without duplicates")
        if self.timeout_min <= 0:
            raise ValueError(f"runner.timeout_min must be positive, got {self.timeout_min}")

    @property
    def n_train_examples(self) -> int:
        """Each pair is used in both directions, for two language pairs."""
        return N_DIRECTIONS * self.pairs_per_lp


def load_doe_config(path: str | Path = "configs/doe.yaml") -> DoeConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    design, data = raw["design"], raw["data"]
    lrs = design["learning_rates"]
    if not all(isinstance(v, (int, float)) for v in lrs):
        raise ValueError(f"learning_rates must be numbers (write 1.0e-4, not 1e-4): {lrs}")
    return DoeConfig(
        learning_rates=tuple(float(v) for v in lrs),
        effective_batches=tuple(int(v) for v in design["effective_batches"]),
        blocks=tuple(int(v) for v in design["blocks"]),
        rng_seed=int(design["rng_seed"]),
        smoke_seed=int(design["smoke_seed"]),
        source=data["source"],
        validation=data["validation"],
        pairs_per_lp=int(data["pairs_per_lp"]),
        subset_seed=int(data["subset_seed"]),
        train_file=data["train_file"],
        sha256_file=data["sha256_file"],
        design_csv=raw["output"]["design_csv"],
        timeout_min=float(raw["runner"]["timeout_min"]),
        fixed=dict(raw.get("fixed", {})),
    )


def format_lr(lr: float) -> str:
    """Short scientific notation used in run IDs and CSVs: 3e-4, 1e-3, 2.5e-4."""
    mantissa, exponent = f"{lr:e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def make_run_id(block: int, lr: float, effective_batch: int) -> str:
    return f"b{block}_lr{format_lr(lr)}_bs{effective_batch}"


@dataclass(frozen=True)
class DesignRow:
    run: RunConfig
    order_in_block: int
    global_order: int

    def as_csv_row(self) -> dict[str, str | int]:
        r = self.run
        return {"run_id": r.run_id, "block": r.block, "order_in_block": self.order_in_block,
                "global_order": self.global_order, "lr": format_lr(r.lr),
                "effective_batch": r.effective_batch, "grad_accum": r.grad_accum, "seed": r.seed}


def make_design(cfg: DoeConfig) -> list[DesignRow]:
    """Blocks in the configured order; within each block all combinations in a random order.

    One `numpy.random.default_rng(cfg.rng_seed)` is used for all blocks, in block order.
    """
    rng = np.random.default_rng(cfg.rng_seed)
    combos = list(product(cfg.learning_rates, cfg.effective_batches))   # fixed reference order
    rows: list[DesignRow] = []
    for block in cfg.blocks:
        for order_in_block, idx in enumerate(rng.permutation(len(combos)), start=1):
            lr, batch = combos[int(idx)]
            run = RunConfig(run_id=make_run_id(block, lr, batch), lr=lr, effective_batch=batch,
                            seed=block, block=block, n_train_examples=cfg.n_train_examples)
            rows.append(DesignRow(run, order_in_block, global_order=len(rows) + 1))
    return rows


def write_design_csv(rows: list[DesignRow], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DESIGN_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row.as_csv_row() for row in rows)


def read_design_csv(path: str | Path, n_train_examples: int) -> list[DesignRow]:
    """Read design.csv back (sorted by global_order); checks grad_accum and run IDs."""
    rows: list[DesignRow] = []
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != DESIGN_COLUMNS:
            raise ValueError(f"unexpected design columns: {reader.fieldnames}")
        for rec in reader:
            run = RunConfig(run_id=rec["run_id"], lr=float(rec["lr"]),
                            effective_batch=int(rec["effective_batch"]), seed=int(rec["seed"]),
                            block=int(rec["block"]), n_train_examples=n_train_examples)
            if run.grad_accum != int(rec["grad_accum"]):
                raise ValueError(f"{run.run_id}: grad_accum does not match the effective batch")
            if run.run_id != make_run_id(run.block, run.lr, run.effective_batch):
                raise ValueError(f"{run.run_id}: run ID does not match its factors")
            rows.append(DesignRow(run, int(rec["order_in_block"]), int(rec["global_order"])))
    return sorted(rows, key=lambda r: r.global_order)


# --------------------------------------------------------------------------- smoke / dry run rows
def extra_rows(prefix: str, configs: list[tuple[float, int]], seed: int,
               n_train_examples: int) -> list[DesignRow]:
    """Rows for smoke or dry runs (not part of the design): block 0, the given seed."""
    rows = []
    for i, (lr, batch) in enumerate(configs, start=1):
        run = RunConfig(run_id=f"{prefix}_lr{format_lr(lr)}_bs{batch}", lr=lr, effective_batch=batch,
                        seed=seed, block=0, n_train_examples=n_train_examples)
        rows.append(DesignRow(run, order_in_block=i, global_order=i))
    return rows


def parse_config_arg(text: str) -> tuple[float, int]:
    """`1e-3:16` -> (0.001, 16)."""
    lr, batch = text.split(":")
    return float(lr), int(batch)


# --------------------------------------------------------------------------- results schema
METRIC_COLUMNS = [*SCORE_COLUMNS, "val_loss", "sec_per_step", "train_seconds", "eval_seconds",
                  "val_seconds", "load_seconds", "peak_rss_mb", "mps_driver_peak_mb",
                  "swap_start_mb", "swap_end_mb", "diverged"]
RESULT_COLUMNS = ["run_id", "block", "seed", "global_order", "lr", "effective_batch", "grad_accum",
                  "n_train_examples", "total_steps", *METRIC_COLUMNS,
                  "attempt", "started_at", "finished_at", "git_sha", "status"]
FAILURE_COLUMNS = ["run_id", "attempt", "status", "exit_code", "seconds", "started_at",
                   "finished_at", "log_file", "message"]


def results_row(row: DesignRow, metrics: dict[str, Any], attempt: int, started_at: str,
                finished_at: str, git_sha: str) -> dict[str, Any]:
    """One results.csv row from the design row and the child's metrics file (exact column order)."""
    r = row.run
    values = {"run_id": r.run_id, "block": r.block, "seed": r.seed, "global_order": row.global_order,
              "lr": format_lr(r.lr), "effective_batch": r.effective_batch, "grad_accum": r.grad_accum,
              "n_train_examples": metrics["n_train_examples"], "total_steps": metrics["total_steps"],
              **{c: metrics[c] for c in METRIC_COLUMNS},
              "attempt": attempt, "started_at": started_at, "finished_at": finished_at,
              "git_sha": git_sha, "status": "ok"}
    return {c: values[c] for c in RESULT_COLUMNS}


# --------------------------------------------------------------------------- training-size table
CANDIDATE_SIZES = (12_800, 16_000, 19_200, 25_600, 32_000)


@dataclass(frozen=True)
class SizePrediction:
    n_examples: int
    pairs_per_lp: int
    minutes_per_run: float
    hours_total: float


@dataclass(frozen=True)
class SizeBasis:
    seconds_per_example: float     # slowest smoke run: train_seconds / examples seen
    load_seconds: float            # largest measured load time
    eval_seconds: float            # largest measured validation-loss + dev-evaluation time
    slowest_run: str


def size_basis(smoke_rows: list[dict[str, Any]]) -> SizeBasis:
    ok = [r for r in smoke_rows if r.get("status") == "ok"]
    if not ok:
        raise ValueError("no successful smoke run")

    def per_example(r: dict[str, Any]) -> float:
        return float(r["train_seconds"]) / (int(r["total_steps"]) * int(r["effective_batch"]))

    slowest = max(ok, key=per_example)
    return SizeBasis(
        seconds_per_example=per_example(slowest),
        load_seconds=max(float(r["load_seconds"]) for r in ok),
        eval_seconds=max(float(r["val_seconds"]) + float(r["eval_seconds"]) for r in ok),
        slowest_run=slowest["run_id"])


def predict_sizes(basis: SizeBasis, candidates: tuple[int, ...] = CANDIDATE_SIZES,
                  n_runs: int = 45) -> list[SizePrediction]:
    out = []
    for n in candidates:
        run_s = basis.load_seconds + basis.eval_seconds + basis.seconds_per_example * n
        out.append(SizePrediction(n, n // N_DIRECTIONS, run_s / 60, n_runs * run_s / 3600))
    return out


def format_size_table(basis: SizeBasis, predictions: list[SizePrediction]) -> str:
    lines = [
        f"Basis: {basis.seconds_per_example:.4f} s per example (slowest smoke run {basis.slowest_run}), "
        f"load {basis.load_seconds:.0f} s, val loss + dev eval {basis.eval_seconds:.0f} s",
        "",
        f"{'examples':>9} {'pairs_per_lp':>12} {'steps 16/32/64':>16} {'min/run':>8} {'h for 45':>9}",
    ]
    for p in predictions:
        steps = "/".join(str(p.n_examples // b) for b in (16, 32, 64))
        lines.append(f"{p.n_examples:>9,} {p.pairs_per_lp:>12} {steps:>16} "
                     f"{p.minutes_per_run:>8.1f} {p.hours_total:>9.1f}")
    lines += ["", "Rule (docs/M2_PLAN.md): <= 50 min per run at 16,000 -> 16,000; otherwise 12,800. "
              "You decide; set pairs_per_lp in configs/doe.yaml."]
    return "\n".join(lines)
