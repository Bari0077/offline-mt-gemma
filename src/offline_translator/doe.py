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
    fixed: dict[str, Any]

    def __post_init__(self) -> None:
        if self.pairs_per_lp <= 0 or self.pairs_per_lp % 16:
            raise ValueError(f"pairs_per_lp {self.pairs_per_lp} must be a positive multiple of 16 "
                             "(so that 4 x pairs_per_lp is divisible by 64)")
        for name in ("learning_rates", "effective_batches", "blocks"):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be non-empty and without duplicates")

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
