"""The whole analysis: validate -> descriptives -> GLM + fallbacks -> Tukey -> figures/tables -> summary."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from offline_translator.analysis import plots, tables
from offline_translator.analysis.data import RESPONSE, DesignSpec, add_categories, validate_design
from offline_translator.analysis.stats import (AnalysisConfig, InteractionCI, ModelResult, PostHoc,
                                               Recommendation, choose_primary, fit_all, interaction_ci,
                                               recommend, run_posthoc, significance_agreement)

SENSITIVITY_DIR = "sensitivity_without_diverged"


@dataclass
class AnalysisResult:
    models: dict[str, ModelResult]
    primary: str
    primary_reason: str
    agree: bool
    differences: list[str]
    posthoc: PostHoc
    recommendation: Recommendation
    summary: str
    files: list[Path] = field(default_factory=list)
    sensitivity: AnalysisResult | None = None
    interaction_ci: InteractionCI | None = None


def _text_table(df: pd.DataFrame, digits: int = 4) -> str:
    return df.to_string(index=False, float_format=lambda v: f"{v:.{digits}g}" if abs(v) < 1e-3
                        and v != 0 else f"{v:.{digits}f}")


def _anova_text(m: ModelResult) -> str:
    head = (f"[{m.name}] response {m.response}: overall model F = {m.model_f:.3f}, "
            f"p = {m.model_p:.4g}; MSE = {m.mse:.5g}, error df = {m.df_resid:g}")
    note = f"\n  note: {m.note}" if m.note else ""
    return f"{head}{note}\n{_text_table(tables.anova_frame(m))}"


def analyse(df_in: pd.DataFrame, spec: DesignSpec, out_dir: Path, cfg: AnalysisConfig,
            check_design: bool = True, run_sensitivity: bool = True,
            title: str = "MAIN ANALYSIS (all runs, diverged runs included)") -> AnalysisResult:
    """Run the analysis on df_in and write tables/, figures/ and summary.txt into out_dir."""
    if check_design:
        validate_design(df_in, spec)
    df = add_categories(df_in, spec)
    cells = tables.cell_order(spec)
    level_orders = {"lr": spec.lr_labels, "effective_batch": spec.batch_levels}
    tab_dir, fig_dir = out_dir / "tables", out_dir / "figures"
    files: list[Path] = []

    raw = tables.raw_table(df, spec)
    cell_desc = tables.cell_descriptives(df, spec)
    level_desc = tables.level_descriptives(df, spec)
    directions = tables.direction_means(df, spec)

    models = fit_all(df, cfg.response)
    primary, reason = choose_primary(models, cfg.alpha)
    agree, differences = significance_agreement(models, cfg.alpha)
    post = run_posthoc(df, models[primary], models["raw"], cfg.alpha, cells, level_orders)
    rec = recommend(df, models[primary], post, cfg.alpha, cells, level_orders)
    assumptions = tables.assumptions_table(models)

    table_specs = [
        (raw, "raw_data", f"Raw {RESPONSE} per combination and block, with mean and SD", 3),
        (cell_desc, "descriptives_combinations", f"{RESPONSE} per combination", 3),
        (level_desc, "descriptives_levels", f"{RESPONSE} per factor level", 3),
        (assumptions, "assumptions", "Shapiro-Wilk and Levene (mean and median centre) p-values", 4),
        (directions, "chrf_per_direction", "Mean chrF++ per direction and combination (secondary)", 2),
    ]
    for name, m in models.items():
        table_specs.append((tables.anova_frame(m), f"anova_{name}",
                            f"Type III ANOVA ({name}), response {m.response}", 4))
    for key, t in post.tables.items():
        table_specs.append((t, f"tukey_{key}", f"Tukey HSD ({key}) with GLM error variance", 4))
    for frame, stem, caption, digits in table_specs:
        tables.write_table(frame, tab_dir, stem, caption, digits)
        files += [tab_dir / f"{stem}.tex", tab_dir / f"{stem}.csv"]

    raw_model = models["raw"]
    ci = interaction_ci(df, raw_model)          # always the raw GLM (chrf_mean), whatever the primary
    files += plots.write_figures(df, spec, cells, raw_model.resid, raw_model.fitted, fig_dir, ci)

    diverged = df.loc[df["diverged"], "run_id"].tolist()
    sections = [
        title,
        cfg.describe(),
        f"DATA\n  runs: {len(df)}; diverged runs: {len(diverged)}"
        + (f" ({', '.join(diverged)})" if diverged else "")
        + f"\n  git_sha: {', '.join(sorted(df['git_sha'].astype(str).unique()))}",
        "RAW DATA (rows = combinations, columns = blocks)\n" + _text_table(raw),
        "DESCRIPTIVES PER COMBINATION\n" + _text_table(cell_desc),
        "DESCRIPTIVES PER FACTOR LEVEL\n" + _text_table(level_desc),
        "ANOVA\n" + "\n\n".join(_anova_text(m) for m in models.values()),
        "INTERACTION PLOT (figures/interaction_plot_ci.pdf)\n" + ci.summary_line(),
        "ASSUMPTIONS (alpha = {})\n".format(cfg.alpha) + _text_table(assumptions)
        + "\n  " + "\n  ".join(f"{n}: assumptions {'hold' if m.assumptions_ok(cfg.alpha) else 'FAIL'}"
                               for n, m in models.items() if n != "hc3"),
        f"MODEL USED FOR THE DECISION: {primary} ({reason})",
        "SIGNIFICANT TERMS: " + "; ".join(
            f"{n}: {', '.join(m.significant_terms(cfg.alpha)) or 'none'}" for n, m in models.items())
        + f"\nRAW, LOG AND HC3 AGREE ON SIGNIFICANT TERMS: {'yes' if agree else 'no'}"
        + ("" if agree else "\n  differences:\n    " + "\n    ".join(differences)),
        "TUKEY HSD (scale: {}){}\n".format(post.scale, f"; {post.note}" if post.note else "")
        + ("\n\n".join(f"[{k}]\n{_text_table(t)}" for k, t in post.tables.items())
           or "no significant effect, no post-hoc comparison"),
        "RECOMMENDATION\n" + rec.text,
        "SECONDARY: MEAN chrF++ PER DIRECTION\n" + _text_table(directions, 2),
    ]

    sensitivity = None
    if run_sensitivity and diverged:
        sens_df = df_in[~df_in["diverged"].astype(bool)]
        sensitivity = analyse(sens_df, spec, out_dir / SENSITIVITY_DIR, cfg, check_design=False,
                              run_sensitivity=False,
                              title=f"SENSITIVITY ANALYSIS (without {len(diverged)} diverged runs)")
        files += sensitivity.files
        same = sensitivity.recommendation.best == rec.best
        sections.append(f"SENSITIVITY ANALYSIS (without diverged runs, see {SENSITIVITY_DIR}/)\n"
                        f"  recommended: {sensitivity.recommendation.best} "
                        f"({'same as' if same else 'DIFFERENT from'} the main analysis)\n"
                        "  significant terms ({}): {}".format(
                            sensitivity.primary,
                            ", ".join(sensitivity.models[sensitivity.primary]
                                      .significant_terms(cfg.alpha)) or "none"))
    elif run_sensitivity:
        sections.append("SENSITIVITY ANALYSIS: not needed, no diverged runs")

    summary = "\n\n".join(sections) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    files.append(out_dir / "summary.txt")
    return AnalysisResult(models, primary, reason, agree, differences, post, rec, summary, files,
                          sensitivity, ci)
