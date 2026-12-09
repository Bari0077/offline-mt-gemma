"""DoE analysis on synthetic data only: validation, statistics, decision rules, end-to-end outputs."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats as sps
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from conftest import REPO, SCRIPTS
from offline_translator.analysis import fake
from offline_translator.analysis.data import (AnalysisInputError, DesignSpec, add_categories,
                                              load_results, validate_design)
from offline_translator.analysis.fake import make_fake_rows, write_fake_results
from offline_translator.analysis.pipeline import SENSITIVITY_DIR, analyse
from offline_translator.analysis.stats import (AnalysisConfig, choose_primary, fit_all,
                                               interaction_ci, levene_tests, partial_eta_squared,
                                               recommend,
                                               run_posthoc, significance_agreement, tukey_hsd)
from offline_translator.doe import load_doe_config

CFG = load_doe_config(REPO / "configs" / "doe.yaml")
SPEC = DesignSpec.from_config(CFG)
CELLS = [f"lr={lr}, bs={bs}" for lr in SPEC.lr_labels for bs in SPEC.batch_levels]
LEVELS = {"lr": SPEC.lr_labels, "effective_batch": SPEC.batch_levels}
EXPECTED_TABLES = ["raw_data", "descriptives_combinations", "descriptives_levels", "assumptions",
                   "chrf_per_direction", "anova_raw", "anova_log", "anova_hc3"]
EXPECTED_FIGURES = ["scatter_lr.pdf", "scatter_effective_batch.pdf", "boxplot_combinations.pdf",
                    "interaction_plot_ci.pdf",
                    "appendix/boxplot_lr.pdf", "appendix/boxplot_effective_batch.pdf",
                    "appendix/interaction_plot.pdf", "appendix/normal_probability_plot.pdf",
                    "appendix/residuals_vs_fitted.pdf", "appendix/residuals_vs_run_order.pdf"]


def fake_csv(tmp_path, seed: int = fake.DEFAULT_SEED, n_diverged: int = 0, name: str = "fake.csv"):
    return write_fake_results(make_fake_rows(CFG, seed, n_diverged), tmp_path / name)


def fake_df(tmp_path, **kw) -> pd.DataFrame:
    return load_results(fake_csv(tmp_path, **kw))


# --------------------------------------------------------------------------- validation
def test_valid_fake_data_passes(tmp_path) -> None:
    validate_design(fake_df(tmp_path), SPEC)


def test_wrong_row_count(tmp_path) -> None:
    df = fake_df(tmp_path).iloc[:44]
    with pytest.raises(AnalysisInputError, match="expected 45 rows, found 44"):
        validate_design(df, SPEC)


def test_combination_without_five_runs(tmp_path) -> None:
    df = fake_df(tmp_path)
    i = df.index[(df["lr"] == "1e-4") & (df["effective_batch"] == 16)][0]
    df.loc[i, "effective_batch"] = 32                # 4 runs in one cell, 6 in another
    with pytest.raises(AnalysisInputError) as e:
        validate_design(df, SPEC)
    assert "lr=1e-4, bs=16: 4 runs, expected 5" in str(e.value)
    assert "lr=1e-4, bs=32: 6 runs, expected 5" in str(e.value)


@pytest.mark.parametrize("column, value, message", [
    ("git_sha", "other", "git_sha must be one value"),
    ("status", "failed", "status is not 'ok'"),
    ("chrf_mean", np.nan, "chrf_mean is empty"),
])
def test_other_validation_errors(tmp_path, column, value, message) -> None:
    df = fake_df(tmp_path)
    df.loc[0, column] = value
    with pytest.raises(AnalysisInputError, match=message):
        validate_design(df, SPEC)


def test_missing_column(tmp_path) -> None:
    path = tmp_path / "missing.csv"
    pd.read_csv(fake_csv(tmp_path)).drop(columns=["swap_end_mb"]).to_csv(path, index=False)
    with pytest.raises(AnalysisInputError, match="swap_end_mb"):
        load_results(path)


def test_lr_labels_are_normalised(tmp_path) -> None:
    df = fake_df(tmp_path)
    assert set(df["lr"]) == {"1e-4", "3e-4", "1e-3"}
    assert list(add_categories(df, SPEC)["lr"].cat.categories) == ["1e-4", "3e-4", "1e-3"]


# --------------------------------------------------------------------------- statistics
def test_partial_eta_squared(tmp_path) -> None:
    assert partial_eta_squared(1.0, 3.0) == pytest.approx(0.25)
    raw = fit_all(add_categories(fake_df(tmp_path), SPEC))["raw"].anova
    ss_err = raw.loc["Residual", "sum_sq"]
    for term in ("lr", "effective_batch", "lr:effective_batch", "block"):
        expected = raw.loc[term, "sum_sq"] / (raw.loc[term, "sum_sq"] + ss_err)
        assert raw.loc[term, "partial_eta_sq"] == pytest.approx(expected)


def test_balanced_design_error_df_is_32(tmp_path) -> None:
    models = fit_all(add_categories(fake_df(tmp_path), SPEC))
    assert models["raw"].df_resid == 32
    assert models["raw"].anova.loc["Residual", "df"] == 32


def test_levene_matches_scipy() -> None:
    rng = np.random.default_rng(1)
    groups = pd.Series(np.repeat(["a", "b", "c"], 6))
    values = pd.Series(rng.normal(0, [1] * 6 + [2] * 6 + [4] * 6))
    out = levene_tests(values, groups)
    samples = [values[groups == g] for g in "abc"]
    assert out["mean"] == pytest.approx(sps.levene(*samples, center="mean").pvalue)
    assert out["median"] == pytest.approx(sps.levene(*samples, center="median").pvalue)


def test_tukey_matches_statsmodels_without_blocks() -> None:
    rng = np.random.default_rng(2026)
    groups = pd.Series(np.repeat(list("ABCD"), 5))
    values = pd.Series(rng.normal(0, 0.3, 20) + groups.map({"A": 0, "B": 0.2, "C": 0.6, "D": 1.1}))
    data = pd.DataFrame({"y": values, "g": groups})
    model = smf.ols("y ~ C(g)", data=data).fit()
    ours = tukey_hsd(values, groups, model.mse_resid, model.df_resid)
    ref = pairwise_tukeyhsd(values, groups, alpha=0.05)
    ref_df = pd.DataFrame(ref._results_table.data[1:], columns=ref._results_table.data[0])
    assert list(ours["group1"]) == list(ref_df["group1"])
    assert list(ours["group2"]) == list(ref_df["group2"])
    np.testing.assert_allclose(ours["meandiff"], ref_df["meandiff"].astype(float), atol=1e-4)
    np.testing.assert_allclose(ours["lower"], ref_df["lower"].astype(float), atol=1e-3)
    np.testing.assert_allclose(ours["upper"], ref_df["upper"].astype(float), atol=1e-3)
    np.testing.assert_allclose(ours["p_adj"], ref_df["p-adj"].astype(float), atol=2e-3)
    assert list(ours["reject"]) == [bool(x) for x in ref_df["reject"]]


def test_tukey_uses_the_given_error_variance() -> None:
    groups = pd.Series(np.repeat(["a", "b"], 5))
    values = pd.Series([0.0] * 5 + [1.0] * 5)
    small, large = tukey_hsd(values, groups, 0.01, 32), tukey_hsd(values, groups, 10.0, 32)
    assert small.loc[0, "reject"] and not large.loc[0, "reject"]


# --------------------------------------------------------------------------- decision rules
@pytest.mark.parametrize("seed, expected", [(fake.DEFAULT_SEED, "raw"), (9, "log"), (10, "hc3")])
def test_primary_model_rule(tmp_path, seed, expected) -> None:
    models = fit_all(add_categories(fake_df(tmp_path, seed=seed), SPEC))
    primary, _ = choose_primary(models, 0.05)
    assert primary == expected
    raw = models["raw"]
    raw_fails = raw.shapiro_p < 0.05 or min(raw.levene_p.values()) < 0.05
    assert (primary != "raw") == raw_fails


def test_unequal_variances_trigger_fallback(tmp_path) -> None:
    df = add_categories(fake_df(tmp_path), SPEC)
    cell = df["cell"] == "lr=1e-4, bs=16"
    centre = df.loc[cell, "chrf_mean"].mean()
    df.loc[cell, "chrf_mean"] = centre + 25 * (df.loc[cell, "chrf_mean"] - centre)
    models = fit_all(df)
    assert not models["raw"].assumptions_ok(0.05)
    assert choose_primary(models, 0.05)[0] in ("log", "hc3")


def test_significance_agreement_reports_differences() -> None:
    def model(terms):
        return SimpleNamespace(significant_terms=lambda alpha: terms)
    agree, diff = significance_agreement(
        {"raw": model(["lr", "lr:effective_batch"]), "log": model(["lr", "lr:effective_batch"]),
         "hc3": model(["lr"])}, 0.05)
    assert not agree
    assert diff == ["lr:effective_batch: raw significant, log significant, hc3 not significant"]
    agree, diff = significance_agreement({n: model(["lr"]) for n in ("raw", "log", "hc3")}, 0.05)
    assert agree and diff == []


def test_recommendation_with_interaction(tmp_path) -> None:
    df = add_categories(fake_df(tmp_path), SPEC)
    models = fit_all(df)
    post = run_posthoc(df, models["raw"], models["raw"], 0.05, CELLS, LEVELS)
    assert list(post.tables) == ["cells"] and len(post.tables["cells"]) == 36
    rec = recommend(df, models["raw"], post, 0.05, CELLS, LEVELS)
    means = df.groupby("cell", observed=True)["chrf_mean"].mean()
    assert rec.basis == "interaction"
    assert rec.best == means.idxmax()                  # highest mean chrF++ wins
    t = post.tables["cells"]
    for other in rec.tied:                             # tied = not significantly different
        row = t[((t.group1 == rec.best) & (t.group2 == other)) | ((t.group2 == rec.best) & (t.group1 == other))]
        assert not row["reject"].iloc[0]


def test_recommendation_with_main_effects_only(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fake, "INTERACTION", {})
    df = add_categories(fake_df(tmp_path), SPEC)
    models = fit_all(df)
    raw = models["raw"]
    assert "lr:effective_batch" not in raw.significant_terms(0.05)
    post = run_posthoc(df, raw, raw, 0.05, CELLS, LEVELS)
    assert "cells" not in post.tables and "lr" in post.tables
    rec = recommend(df, raw, post, 0.05, CELLS, LEVELS)
    assert rec.basis == "main effects"
    assert rec.best.startswith("lr=3e-4") or rec.best.startswith("lr=1e-3")
    means = df.groupby("cell", observed=True)["chrf_mean"].mean()
    assert all(means[rec.best] >= means[c] for c in rec.tied)


# --------------------------------------------------------------------------- end to end
def test_end_to_end_cli(tmp_path, run_script, capsys) -> None:
    out = tmp_path / "report"
    run_script(SCRIPTS / "analyze_doe.py", ["--input", str(fake_csv(tmp_path)), "--out", str(out)])
    printed = capsys.readouterr().out
    for text in ("ANALYSIS CONFIGURATION",
                 "chrf_mean ~ C(lr, Sum) * C(effective_batch, Sum) + C(block, Sum)",
                 "Sum (effect coding", "alpha           : 0.05", "Levene centre   : mean and median",
                 "RECOMMENDATION"):
        assert text in printed
    for stem in [*EXPECTED_TABLES, "tukey_cells"]:
        tex = (out / "tables" / f"{stem}.tex").read_text(encoding="utf-8")
        assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
        assert (out / "tables" / f"{stem}.csv").exists()
    for fig in EXPECTED_FIGURES:
        assert (out / "figures" / fig).read_bytes()[:4] == b"%PDF"
    summary = (out / "summary.txt").read_text(encoding="utf-8")
    assert "MODEL USED FOR THE DECISION: raw" in summary
    assert "RAW, LOG AND HC3 AGREE ON SIGNIFICANT TERMS: yes" in summary
    assert "SECONDARY: MEAN chrF++ PER DIRECTION" in summary
    assert "SENSITIVITY ANALYSIS: not needed" in summary
    assert "interaction plot CI: ±" in summary and "interaction plot CI: ±" in printed
    assert summary.index("interaction") < summary.index("Recommended combination")
    assert not list(tmp_path.rglob("results.csv"))
    raw = pd.read_csv(out / "tables" / "raw_data.csv")
    assert raw.shape == (9, 2 + 5 + 2)


def test_end_to_end_is_deterministic(tmp_path) -> None:
    cfg = AnalysisConfig()
    df = fake_df(tmp_path)
    a = analyse(df, SPEC, tmp_path / "a", cfg)
    b = analyse(df, SPEC, tmp_path / "b", cfg)
    assert a.summary == b.summary


def test_end_to_end_with_diverged_runs(tmp_path) -> None:
    df = fake_df(tmp_path, n_diverged=2)
    result = analyse(df, SPEC, tmp_path / "report", AnalysisConfig())
    assert "runs: 45; diverged runs: 2" in result.summary       # diverged runs stay in
    assert result.sensitivity is not None
    assert "runs: 43; diverged runs: 0" in result.sensitivity.summary
    assert (tmp_path / "report" / SENSITIVITY_DIR / "summary.txt").exists()
    assert (tmp_path / "report" / SENSITIVITY_DIR / "figures" / "boxplot_combinations.pdf").exists()
    assert "SENSITIVITY ANALYSIS (without diverged runs" in result.summary


def test_disagreement_is_listed_in_summary(tmp_path) -> None:
    df = fake_df(tmp_path, n_diverged=2)
    result = analyse(df, SPEC, tmp_path / "report", AnalysisConfig())
    line = "RAW, LOG AND HC3 AGREE ON SIGNIFICANT TERMS: " + ("yes" if result.agree else "no")
    assert line in result.summary
    for d in result.differences:
        assert d in result.summary


def test_cli_error_for_incomplete_results(tmp_path, run_script) -> None:
    path = tmp_path / "short.csv"
    pd.read_csv(fake_csv(tmp_path)).iloc[:44].to_csv(path, index=False)
    with pytest.raises(SystemExit, match="expected 45 rows, found 44"):
        run_script(SCRIPTS / "analyze_doe.py", ["--input", str(path), "--out", str(tmp_path / "r")])
    assert not (tmp_path / "r").exists()


# --------------------------------------------------------------------------- interaction-plot CI
FORMULA = "chrf_mean ~ C(lr, Sum) * C(effective_batch, Sum) + C(block, Sum)"


def test_interaction_ci_matches_independent_glm(tmp_path) -> None:
    df = fake_df(tmp_path)
    result = analyse(df, SPEC, tmp_path / "report", AnalysisConfig())
    assert (tmp_path / "report" / "figures" / "interaction_plot_ci.pdf").read_bytes()[:4] == b"%PDF"
    assert (tmp_path / "report" / "figures" / "appendix" / "interaction_plot.pdf").exists()

    glm = smf.ols(FORMULA, data=df).fit()                     # independent fit on the loaded CSV
    expected = sps.t.ppf(0.975, glm.df_resid) * np.sqrt(glm.mse_resid / 5)
    ci = result.interaction_ci
    assert ci is not None and ci.model == "raw" and ci.balanced
    assert glm.df_resid == 32 and ci.df_e == 32
    assert ci.ms_e == pytest.approx(glm.mse_resid) and ci.t == pytest.approx(sps.t.ppf(0.975, 32))
    assert set(ci.n.values()) == {5} and len(ci.half_width) == 9
    assert all(v == pytest.approx(expected) for v in ci.half_width.values())
    line = (f"interaction plot CI: ±{expected:.4f}, t={sps.t.ppf(0.975, 32):.4f}, "
            f"MS_E={glm.mse_resid:.6g}, df_E=32, n=5")
    assert line in result.summary
    assert line in (tmp_path / "report" / "summary.txt").read_text(encoding="utf-8")


def test_interaction_ci_unbalanced_sensitivity(tmp_path) -> None:
    result = analyse(fake_df(tmp_path, n_diverged=2), SPEC, tmp_path / "report", AnalysisConfig())
    ci = result.sensitivity.interaction_ci
    assert not ci.balanced and sum(ci.n.values()) == 43
    for key, n in ci.n.items():
        assert ci.half_width[key] == pytest.approx(ci.t * np.sqrt(ci.ms_e / n))
    assert "n=4 to 5 (per combination)" in result.sensitivity.summary
    assert (tmp_path / "report" / SENSITIVITY_DIR / "figures" / "interaction_plot_ci.pdf").exists()


def test_interaction_ci_refuses_other_models(tmp_path) -> None:
    df = add_categories(fake_df(tmp_path), SPEC)
    models = fit_all(df)
    with pytest.raises(ValueError, match="raw GLM"):
        interaction_ci(df, models["log"])
