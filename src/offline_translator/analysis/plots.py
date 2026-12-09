"""PDF figures (matplotlib, Agg backend): main figures and the appendix diagnostics."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from offline_translator.analysis.data import RESPONSE, DesignSpec  # noqa: E402
from offline_translator.analysis.stats import InteractionCI  # noqa: E402

# Categorical slots 1-3 of the reference palette (validated all-pairs), plus marker shapes so
# identity never depends on colour alone.
SERIES_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a")
MARKERS = ("o", "s", "^")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
Y_LABEL = "chrF++ (mean of 4 directions)"
JITTER_SEED = 0


def _style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="pdf")
    plt.close(fig)


def _levels(spec: DesignSpec, factor: str) -> list:
    return spec.lr_labels if factor == "lr" else spec.batch_levels


def _label(factor: str) -> str:
    return "learning rate" if factor == "lr" else "effective batch"


def scatter_by_factor(df: pd.DataFrame, spec: DesignSpec, factor: str, colour_by: str,
                      path: Path) -> None:
    """Y vs one factor, all runs with small horizontal jitter, coloured by the other factor."""
    rng = np.random.default_rng(JITTER_SEED)
    x_levels, c_levels = _levels(spec, factor), _levels(spec, colour_by)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    offsets = np.linspace(-0.18, 0.18, len(c_levels))
    for i, level in enumerate(c_levels):
        sub = df[df[colour_by] == level]
        x = np.array([x_levels.index(v) for v in sub[factor]], dtype=float)
        x += offsets[i] + rng.uniform(-0.04, 0.04, len(x))
        ax.scatter(x, sub[RESPONSE], s=36, color=SERIES_COLOURS[i], marker=MARKERS[i],
                   edgecolor="white", linewidth=0.8, label=f"{_label(colour_by)} {level}", zorder=3)
    ax.set_xticks(range(len(x_levels)), [str(v) for v in x_levels])
    ax.set_xlabel(_label(factor))
    ax.set_ylabel(Y_LABEL)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    _save(fig, path)


def boxplot_groups(df: pd.DataFrame, column: str, order: list, path: Path, xlabel: str) -> None:
    data = [df.loc[df[column] == g, RESPONSE].to_numpy() for g in order]
    fig, ax = plt.subplots(figsize=(max(4.5, 0.85 * len(order) + 1.5), 4))
    # every run is drawn on top, so the separate outlier markers are switched off
    ax.boxplot(data, widths=0.5, showfliers=False,
               medianprops={"color": SERIES_COLOURS[0], "linewidth": 2},
               boxprops={"color": MUTED}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    rng = np.random.default_rng(JITTER_SEED)
    for i, y in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(y)), y, s=14, color=INK, alpha=0.6, zorder=3)
    ax.set_xticks(range(1, len(order) + 1), [str(g).replace(", ", "\n") for g in order],
                  fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(Y_LABEL)
    _style(ax)
    _save(fig, path)


def interaction_plot(df: pd.DataFrame, spec: DesignSpec, path: Path) -> None:
    means = df.groupby(["lr", "effective_batch"], observed=False)[RESPONSE].mean()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for i, bs in enumerate(spec.batch_levels):
        y = [means.get((lr, bs), np.nan) for lr in spec.lr_labels]
        ax.plot(range(len(spec.lr_labels)), y, color=SERIES_COLOURS[i], marker=MARKERS[i],
                linewidth=2, markersize=8, label=f"effective batch {bs}")
    ax.set_xticks(range(len(spec.lr_labels)), spec.lr_labels)
    ax.set_xlabel("learning rate")
    ax.set_ylabel(f"mean {Y_LABEL}")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    _save(fig, path)


CI_NOTE = "error bars: 95 % CI of the mean (ANOVA error)"
CI_OFFSETS = (-0.1, 0.0, 0.1)                  # sideways shift per batch line, so bars do not overlap


def interaction_plot_ci(df: pd.DataFrame, spec: DesignSpec, ci: InteractionCI, path: Path) -> None:
    """Interaction plot with 95 % CIs from the ANOVA error (main figure; slide-readable fonts)."""
    means = df.groupby(["lr", "effective_batch"], observed=False)[RESPONSE].mean()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    offsets = CI_OFFSETS if len(spec.batch_levels) == len(CI_OFFSETS) else \
        np.linspace(-0.1, 0.1, len(spec.batch_levels))
    x0 = np.arange(len(spec.lr_labels), dtype=float)
    for i, bs in enumerate(spec.batch_levels):
        y = [means.get((lr, bs), np.nan) for lr in spec.lr_labels]
        err = [ci.half_width.get((str(lr), int(bs)), np.nan) for lr in spec.lr_labels]
        ax.errorbar(x0 + offsets[i], y, yerr=err, color=SERIES_COLOURS[i], marker=MARKERS[i],
                    linewidth=2, markersize=8, capsize=5, elinewidth=1.5, capthick=1.5,
                    label=f"effective batch {bs}", zorder=3)
    ax.set_xticks(range(len(spec.lr_labels)), spec.lr_labels, fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_xlim(-0.5, len(spec.lr_labels) - 0.5)
    ax.set_xlabel("learning rate", fontsize=12)
    ax.set_ylabel(f"mean {Y_LABEL}", fontsize=12)
    ax.legend(frameon=False, fontsize=11)
    _style(ax)
    fig.text(0.99, 0.01, CI_NOTE, ha="right", va="bottom", fontsize=11, color=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, format="pdf")
    plt.close(fig)


def normal_probability_plot(resid: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    ax.scatter(osm, osr, s=18, color=SERIES_COLOURS[0], zorder=3)
    ax.plot(osm, slope * np.asarray(osm) + intercept, color=MUTED, linewidth=1)
    ax.set_xlabel("theoretical normal quantile")
    ax.set_ylabel("ordered residual")
    _style(ax)
    _save(fig, path)


def residuals_vs(x: pd.Series, resid: pd.Series, xlabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.scatter(x, resid, s=18, color=SERIES_COLOURS[0], zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("residual")
    _style(ax)
    _save(fig, path)


def write_figures(df: pd.DataFrame, spec: DesignSpec, cells: list[str], resid: pd.Series,
                  fitted: pd.Series, fig_dir: Path, ci: InteractionCI) -> list[Path]:
    """Main figures in fig_dir, diagnostics in fig_dir/appendix. Returns the written paths."""
    app = fig_dir / "appendix"
    paths = {
        "scatter_lr": fig_dir / "scatter_lr.pdf",
        "scatter_batch": fig_dir / "scatter_effective_batch.pdf",
        "box_cells": fig_dir / "boxplot_combinations.pdf",
        "interaction_ci": fig_dir / "interaction_plot_ci.pdf",
        "box_lr": app / "boxplot_lr.pdf",
        "box_batch": app / "boxplot_effective_batch.pdf",
        "interaction": app / "interaction_plot.pdf",
        "normal": app / "normal_probability_plot.pdf",
        "resid_fitted": app / "residuals_vs_fitted.pdf",
        "resid_order": app / "residuals_vs_run_order.pdf",
    }
    scatter_by_factor(df, spec, "lr", "effective_batch", paths["scatter_lr"])
    scatter_by_factor(df, spec, "effective_batch", "lr", paths["scatter_batch"])
    boxplot_groups(df, "cell", cells, paths["box_cells"], "combination")
    boxplot_groups(df, "lr", spec.lr_labels, paths["box_lr"], "learning rate")
    boxplot_groups(df, "effective_batch", spec.batch_levels, paths["box_batch"], "effective batch")
    interaction_plot(df, spec, paths["interaction"])
    interaction_plot_ci(df, spec, ci, paths["interaction_ci"])
    normal_probability_plot(resid, paths["normal"])
    residuals_vs(fitted, resid, "fitted value", paths["resid_fitted"])
    residuals_vs(df.loc[resid.index, "global_order"], resid, "run order (global_order)",
                 paths["resid_order"])
    return list(paths.values())
