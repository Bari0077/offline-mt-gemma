"""Stage F report: gap closed towards OPUS-MT Marian and the learning-curve figure.

Compute only: no threshold and no fallback decision. Reads CSVs, never loads a model.
gap_closed = (G - Z) / (M - Z) per direction and for the mean, with G = final Gemma 3 270M + LoRA,
Z = zero-shot Gemma 3 270M, M = OPUS-MT Marian (chrF++ on full FLORES+ dev).
"""
from __future__ import annotations

import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from offline_translator.evaluation import DIRECTION_KEYS

ZERO_SHOT, MARIAN = "gemma_zeroshot", "opus_mt_marian"
FALLBACK_KEYS = [*DIRECTION_KEYS, "mean"]
FALLBACK_COLUMNS = ["run_id", "n_train_examples", "seed", "direction", "chrf_final", "chrf_zeroshot",
                    "chrf_marian", "gap_closed"]
DOE_SEED1_RUN = "b1_lr3e-4_bs16"


def gap_closed(g: float, z: float, m: float) -> float:
    """(G - Z) / (M - Z); NaN if Marian does not beat zero-shot (undefined ratio)."""
    return (g - z) / (m - z) if m != z else math.nan


def baseline_scores(baselines: list[dict[str, str]]) -> tuple[dict[str, float], dict[str, float]]:
    by_system = {r["system"]: r for r in baselines}
    missing = [s for s in (ZERO_SHOT, MARIAN) if s not in by_system]
    if missing:
        raise ValueError(f"baselines file has no row for {missing}")
    return tuple({k: float(by_system[s][f"chrf_{k}"]) for k in FALLBACK_KEYS}   # type: ignore[return-value]
                 for s in (ZERO_SHOT, MARIAN))


def fallback_rows(final: list[dict[str, str]], baselines: list[dict[str, str]]) -> list[dict[str, Any]]:
    """One row per successful final run and direction (4 directions + mean), smallest run first."""
    z, m = baseline_scores(baselines)
    ok = sorted((r for r in final if r.get("status") == "ok"), key=lambda r: int(r["n_train_examples"]))
    out = []
    for r in ok:
        for k in FALLBACK_KEYS:
            g = float(r[f"chrf_{k}"])
            out.append({"run_id": r["run_id"], "n_train_examples": int(r["n_train_examples"]),
                        "seed": int(r["seed"]), "direction": k, "chrf_final": g,
                        "chrf_zeroshot": z[k], "chrf_marian": m[k],
                        "gap_closed": round(gap_closed(g, z[k], m[k]), 4)})
    return out


def write_fallback_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FALLBACK_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class DoePoint:
    n_train_examples: int
    seed1_chrf: float | None       # run b1_lr3e-4_bs16
    mean: float
    sd: float                      # sample SD (ddof = 1)
    n_seeds: int


def doe_point(doe_rows: list[dict[str, str]], seed1_run: str = DOE_SEED1_RUN) -> DoePoint:
    """The DoE runs of the chosen combination (already filtered to lr and batch)."""
    if not doe_rows:
        raise ValueError("no DoE run of the chosen combination")
    sizes = {int(r["n_train_examples"]) for r in doe_rows}
    if len(sizes) != 1:
        raise ValueError(f"DoE runs with different training sizes: {sorted(sizes)}")
    values = [float(r["chrf_mean"]) for r in doe_rows]
    seed1 = [float(r["chrf_mean"]) for r in doe_rows if r["run_id"] == seed1_run]
    return DoePoint(sizes.pop(), seed1[0] if seed1 else None, statistics.mean(values),
                    statistics.stdev(values) if len(values) > 1 else math.nan, len(values))


def learning_curve_figure(final: list[dict[str, str]], doe: DoePoint, path: str | Path,
                          title: str = "Gemma 3 270M + LoRA, FLORES+ dev") -> None:
    """chrf_mean vs training examples (log x): final runs (seed 1) and the DoE point (separate markers)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from offline_translator.analysis.plots import INK, SERIES_COLOURS, _save, _style

    ok = sorted((r for r in final if r.get("status") == "ok"), key=lambda r: int(r["n_train_examples"]))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    if ok:
        ax.plot([int(r["n_train_examples"]) for r in ok], [float(r["chrf_mean"]) for r in ok],
                color=SERIES_COLOURS[0], marker="o", linewidth=1.5, label="final runs (seed 1)")
    x = doe.n_train_examples
    ax.errorbar([x], [doe.mean], yerr=[doe.sd], color=SERIES_COLOURS[1], marker="s", capsize=4,
                linestyle="none", label=f"DoE mean ± SD ({doe.n_seeds} seeds)")
    if doe.seed1_chrf is not None:
        ax.plot([x], [doe.seed1_chrf], color=SERIES_COLOURS[2], marker="^", linestyle="none",
                markersize=7, label="DoE seed 1 (b1_lr3e-4_bs16)")
    ax.set_xscale("log")
    sizes = sorted({x, *(int(r["n_train_examples"]) for r in ok)})
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("training examples (log scale)", color=INK)
    ax.set_ylabel("chrF++ (mean of 4 directions)", color=INK)
    ax.set_title(title, fontsize=9, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, Path(path))
