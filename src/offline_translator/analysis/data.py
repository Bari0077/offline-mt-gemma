"""Load results.csv and check that it is the complete, balanced 3x3 design in 5 blocks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from offline_translator.doe import RESULT_COLUMNS, DoeConfig, format_lr
from offline_translator.evaluation import DIRECTION_KEYS

RESPONSE = "chrf_mean"
FACTORS = ("lr", "effective_batch")
DIRECTION_COLUMNS = [f"chrf_{k}" for k in DIRECTION_KEYS]


class AnalysisInputError(ValueError):
    """The results file is not a complete, valid DoE result set."""


@dataclass(frozen=True)
class DesignSpec:
    """Expected factor levels and blocks (from configs/doe.yaml)."""
    learning_rates: tuple[float, ...]
    effective_batches: tuple[int, ...]
    blocks: tuple[int, ...]

    @classmethod
    def from_config(cls, cfg: DoeConfig) -> DesignSpec:
        return cls(tuple(cfg.learning_rates), tuple(cfg.effective_batches), tuple(cfg.blocks))

    @property
    def lr_labels(self) -> list[str]:
        return [format_lr(v) for v in sorted(self.learning_rates)]

    @property
    def batch_levels(self) -> list[int]:
        return sorted(self.effective_batches)

    @property
    def n_cells(self) -> int:
        return len(self.learning_rates) * len(self.effective_batches)

    @property
    def n_rows(self) -> int:
        return self.n_cells * len(self.blocks)


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0", "", "nan"}:
        return False
    raise AnalysisInputError(f"cannot read diverged value {value!r}")


def load_results(path: str | Path) -> pd.DataFrame:
    """Read a results CSV with the stage-D schema; lr becomes an ordered label ("1e-4", ...)."""
    df = pd.read_csv(path, dtype={"run_id": str, "git_sha": str, "status": str})
    missing = [c for c in RESULT_COLUMNS if c not in df.columns]
    if missing:
        raise AnalysisInputError(f"{path}: missing columns {missing}")
    df["lr_value"] = df["lr"].astype(float)
    df["lr"] = df["lr_value"].map(format_lr)
    df["effective_batch"] = df["effective_batch"].astype(int)
    df["block"] = df["block"].astype(int)
    df["diverged"] = df["diverged"].map(_parse_bool)
    return df


def add_categories(df: pd.DataFrame, spec: DesignSpec) -> pd.DataFrame:
    """Ordered categoricals so tables, figures and model terms use the numeric level order."""
    out = df.copy()
    out["lr"] = pd.Categorical(out["lr"], categories=spec.lr_labels, ordered=True)
    out["effective_batch"] = pd.Categorical(out["effective_batch"], categories=spec.batch_levels,
                                            ordered=True)
    out["block"] = pd.Categorical(out["block"], categories=sorted(spec.blocks), ordered=True)
    out["cell"] = cell_labels(out)
    return out


def cell_label(lr: str, batch: int) -> str:
    return f"lr={lr}, bs={batch}"


def cell_labels(df: pd.DataFrame) -> pd.Series:
    return pd.Series([cell_label(lr, int(b)) for lr, b in zip(df["lr"], df["effective_batch"])],
                     index=df.index)


def ordered_cells(spec: DesignSpec) -> list[str]:
    return [cell_label(lr, b) for lr in spec.lr_labels for b in spec.batch_levels]


def validate_design(df: pd.DataFrame, spec: DesignSpec) -> None:
    """Raise AnalysisInputError unless the data are exactly the balanced design."""
    errors: list[str] = []
    if len(df) != spec.n_rows:
        errors.append(f"expected {spec.n_rows} rows, found {len(df)}")
    dupes = df["run_id"][df["run_id"].duplicated()].tolist()
    if dupes:
        errors.append(f"duplicate run_id: {dupes}")
    unknown_lr = sorted(set(df["lr"]) - set(spec.lr_labels))
    unknown_bs = sorted(set(df["effective_batch"]) - set(spec.batch_levels))
    unknown_block = sorted(set(df["block"]) - set(spec.blocks))
    if unknown_lr or unknown_bs or unknown_block:
        errors.append(f"unknown levels: lr {unknown_lr}, effective_batch {unknown_bs}, "
                      f"block {unknown_block}")
    n_blocks = len(spec.blocks)
    counts = df.groupby(["lr", "effective_batch"]).size()
    for lr in spec.lr_labels:
        for bs in spec.batch_levels:
            n = int(counts.get((lr, bs), 0))
            if n != n_blocks:
                errors.append(f"{cell_label(lr, bs)}: {n} runs, expected {n_blocks}")
    per_block = df.groupby(["block", "lr", "effective_batch"]).size()
    if (per_block > 1).any():
        errors.append("a combination occurs more than once in a block: "
                      f"{per_block[per_block > 1].index.tolist()}")
    if df[RESPONSE].isna().any():
        errors.append(f"{RESPONSE} is empty for {df.loc[df[RESPONSE].isna(), 'run_id'].tolist()}")
    bad_status = df.loc[df["status"] != "ok", "run_id"].tolist()
    if bad_status:
        errors.append(f"status is not 'ok' for {bad_status}")
    shas = sorted(df["git_sha"].dropna().unique())
    if len(shas) != 1:
        errors.append(f"git_sha must be one value for all runs, found {shas}")
    if errors:
        raise AnalysisInputError("results do not form the complete design:\n  - " + "\n  - ".join(errors))
