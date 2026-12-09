"""GLM / ANOVA with blocks, assumption checks, fallbacks and Tukey HSD with the GLM error variance."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

from offline_translator.analysis.data import RESPONSE, cell_label

ALPHA = 0.05
LEVENE_CENTRES = ("mean", "median")
MODEL_NAMES = ("raw", "log", "hc3")
TERM_NAMES = {
    "C(lr, Sum)": "lr",
    "C(effective_batch, Sum)": "effective_batch",
    "C(lr, Sum):C(effective_batch, Sum)": "lr:effective_batch",
    "C(block, Sum)": "block",
    "Residual": "Residual",
}
TERM_ORDER = ["lr", "effective_batch", "lr:effective_batch", "block", "Residual"]
INTERACTION = "lr:effective_batch"


def model_formula(response: str = RESPONSE) -> str:
    return f"{response} ~ C(lr, Sum) * C(effective_batch, Sum) + C(block, Sum)"


@dataclass(frozen=True)
class AnalysisConfig:
    response: str = RESPONSE
    alpha: float = ALPHA
    contrasts: str = "Sum (effect coding, sums to zero)"
    anova_type: int = 3
    levene_centres: tuple[str, ...] = LEVENE_CENTRES
    normality_test: str = "Shapiro-Wilk on GLM residuals"
    tukey: str = ("Tukey HSD (Tukey-Kramer) with GLM MSE and error df, "
                  "studentized range distribution (scipy)")
    fallbacks: str = "log transform, then HC3-robust ANOVA (Wald, typ 3); ART noted as alternative"
    failure_rule: str = ("assumptions fail if Shapiro-Wilk p < alpha OR Levene p < alpha "
                         "with either centre (mean or median)")

    @property
    def formula(self) -> str:
        return model_formula(self.response)

    def describe(self) -> str:
        lines = [
            "ANALYSIS CONFIGURATION",
            f"  response        : {self.response}",
            f"  formula         : {self.formula}",
            f"  factors         : lr (categorical, 3 levels), effective_batch (categorical, 3 levels)",
            f"  blocking factor : block (= seed, 5 levels)",
            f"  contrasts       : {self.contrasts}",
            f"  ANOVA           : statsmodels anova_lm(typ={self.anova_type}); overall model F-test",
            f"  effect size     : partial eta squared = SS_effect / (SS_effect + SS_error)",
            f"  alpha           : {self.alpha}",
            f"  normality       : {self.normality_test}",
            f"  Levene centre   : {' and '.join(self.levene_centres)} (both reported), "
            "across the 9 combinations",
            f"  failure rule    : {self.failure_rule}",
            f"  fallbacks       : {self.fallbacks}",
            f"  post hoc        : {self.tukey}",
        ]
        return "\n".join(lines)


@dataclass
class ModelResult:
    """One fitted ANOVA: raw response, log response, or HC3-robust on the raw response."""
    name: str
    response: str
    anova: pd.DataFrame            # index: TERM_ORDER; sum_sq, df, F, p, partial_eta_sq
    model_f: float
    model_p: float
    mse: float
    df_resid: float
    resid: pd.Series
    fitted: pd.Series
    shapiro_p: float
    levene_p: dict[str, float]
    note: str = ""

    def assumptions_ok(self, alpha: float) -> bool:
        return self.shapiro_p >= alpha and all(p >= alpha for p in self.levene_p.values())

    def significant_terms(self, alpha: float) -> list[str]:
        effects = self.anova.drop(index="Residual")
        return [t for t in effects.index if effects.loc[t, "p"] < alpha]


def _tidy_anova(table: pd.DataFrame, with_eta: bool) -> pd.DataFrame:
    t = table.drop(index="Intercept").rename(index=TERM_NAMES, columns={"PR(>F)": "p"})
    t = t.loc[TERM_ORDER, ["sum_sq", "df", "F", "p"]].copy()
    ss_err = t.loc["Residual", "sum_sq"]
    t["partial_eta_sq"] = t["sum_sq"] / (t["sum_sq"] + ss_err) if with_eta else np.nan
    t.loc["Residual", "partial_eta_sq"] = np.nan
    return t


def partial_eta_squared(ss_effect: float, ss_error: float) -> float:
    return ss_effect / (ss_effect + ss_error)


def levene_tests(values: pd.Series, groups: pd.Series) -> dict[str, float]:
    samples = [values[groups == g].to_numpy() for g in pd.unique(groups)]
    return {c: float(stats.levene(*samples, center=c).pvalue) for c in LEVENE_CENTRES}


def log_response(y: pd.Series) -> tuple[pd.Series, str]:
    if (y > 0).all():
        return np.log(y), ""
    return np.log1p(y), "response has values <= 0, so log(y + 1) is used"


def model_response(df: pd.DataFrame, model: ModelResult) -> pd.Series:
    """The response on the scale the model was fitted on."""
    return log_response(df[RESPONSE])[0] if model.name == "log" else df[model.response]


def fit_model(df: pd.DataFrame, name: str = "raw", response: str = RESPONSE) -> ModelResult:
    """Fit the blocked GLM. name: 'raw', 'log' (log of the response) or 'hc3' (robust Wald ANOVA)."""
    data = df.copy()
    note = ""
    y_col = response
    if name == "log":
        y_col = f"log_{response}"
        data[y_col], note = log_response(data[response])
    elif name not in ("raw", "hc3"):
        raise ValueError(f"unknown model {name!r}")
    model = smf.ols(model_formula(y_col), data=data).fit()
    robust = "hc3" if name == "hc3" else None
    table = anova_lm(model, typ=3, robust=robust)
    anova = _tidy_anova(table, with_eta=robust is None)
    if name == "hc3":
        note = "Wald F-tests with HC3 covariance; partial eta squared is not defined for these"
    resid = model.resid
    shapiro_p = float(stats.shapiro(resid).pvalue)
    levene_p = levene_tests(data[y_col], data["cell"])
    return ModelResult(name=name, response=y_col, anova=anova, model_f=float(model.fvalue),
                       model_p=float(model.f_pvalue), mse=float(model.mse_resid),
                       df_resid=float(model.df_resid), resid=resid, fitted=model.fittedvalues,
                       shapiro_p=shapiro_p, levene_p=levene_p, note=note)


def fit_all(df: pd.DataFrame, response: str = RESPONSE) -> dict[str, ModelResult]:
    return {name: fit_model(df, name, response) for name in MODEL_NAMES}


def choose_primary(models: dict[str, ModelResult], alpha: float) -> tuple[str, str]:
    """Decision rule from the spec: raw if assumptions hold, else log if its assumptions hold, else HC3."""
    raw, log = models["raw"], models["log"]
    if raw.assumptions_ok(alpha):
        return "raw", "assumptions hold for the raw response"
    if log.assumptions_ok(alpha):
        return "log", "assumptions fail for the raw response but hold after the log transform"
    return "hc3", ("assumptions fail for the raw and the log response; HC3-robust ANOVA on the raw "
                   "response is used (ART would be an alternative)")


def significance_agreement(models: dict[str, ModelResult], alpha: float) -> tuple[bool, list[str]]:
    """Do raw, log and HC3 flag the same terms as significant? Returns (agree, differences)."""
    sig = {name: set(m.significant_terms(alpha)) for name, m in models.items()}
    differences = []
    for term in TERM_ORDER[:-1]:
        flags = {name: term in s for name, s in sig.items()}
        if len(set(flags.values())) > 1:
            differences.append(f"{term}: " + ", ".join(
                f"{name} {'significant' if f else 'not significant'}" for name, f in flags.items()))
    return not differences, differences


# --------------------------------------------------------------------------- Tukey
def tukey_hsd(values: pd.Series, groups: pd.Series, mse: float, df_resid: float,
              alpha: float = ALPHA, order: list[str] | None = None) -> pd.DataFrame:
    """All pairwise comparisons with a given error variance (Tukey-Kramer for unequal n).

    Columns follow statsmodels' pairwise_tukeyhsd: meandiff = mean(group2) - mean(group1).
    """
    levels = order if order is not None else sorted(pd.unique(groups))
    levels = [g for g in levels if (groups == g).any()]
    means = {g: float(values[groups == g].mean()) for g in levels}
    counts = {g: int((groups == g).sum()) for g in levels}
    k = len(levels)
    q_crit = float(stats.studentized_range.ppf(1 - alpha, k, df_resid))
    rows = []
    for g1, g2 in combinations(levels, 2):
        diff = means[g2] - means[g1]
        se = float(np.sqrt(mse / 2 * (1 / counts[g1] + 1 / counts[g2])))
        q = abs(diff) / se
        p = float(stats.studentized_range.sf(q, k, df_resid))
        rows.append({"group1": g1, "group2": g2, "meandiff": diff, "se": se, "q": q, "p_adj": p,
                     "lower": diff - q_crit * se, "upper": diff + q_crit * se, "reject": p < alpha})
    return pd.DataFrame(rows)


def tied_with(tukey: pd.DataFrame, best: str) -> list[str]:
    """Groups whose comparison with `best` is not significant (best itself excluded)."""
    involved = tukey[(tukey["group1"] == best) | (tukey["group2"] == best)]
    tied = involved[~involved["reject"]]
    return [g2 if g1 == best else g1 for g1, g2 in zip(tied["group1"], tied["group2"])]


@dataclass
class PostHoc:
    """Tukey tables keyed by 'cells', 'lr' or 'effective_batch', and the scale they were run on."""
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    scale: str = ""
    note: str = ""


def run_posthoc(df: pd.DataFrame, primary: ModelResult, raw: ModelResult, alpha: float,
                cell_order: list[str], level_orders: dict[str, list]) -> PostHoc:
    """Cells if the interaction is significant in the primary model, else significant main effects."""
    error_model = raw if primary.name == "hc3" else primary
    y = model_response(df, error_model)
    post = PostHoc(scale=error_model.response)
    if primary.name == "hc3":
        post.note = "HC3 primary: Tukey uses the classical GLM MSE of the raw model; interpret with care"
    significant = primary.significant_terms(alpha)
    if INTERACTION in significant:
        post.tables["cells"] = tukey_hsd(y, df["cell"], error_model.mse, error_model.df_resid, alpha,
                                         order=cell_order)
        return post
    for factor in ("lr", "effective_batch"):
        if factor in significant:
            groups = df[factor].astype(str)
            post.tables[factor] = tukey_hsd(y, groups, error_model.mse, error_model.df_resid, alpha,
                                            order=[str(v) for v in level_orders[factor]])
    return post


# --------------------------------------------------------------------------- interaction-plot CI
@dataclass(frozen=True)
class InteractionCI:
    """95 % CI of a cell mean from the ANOVA error: half-width = t(0.975, df_E) * sqrt(MS_E / n)."""
    model: str                                  # always the raw GLM (chrf_mean, model_formula())
    formula: str
    t: float
    ms_e: float
    df_e: float
    n: dict[tuple[str, int], int]               # runs per (lr label, effective batch) in the fit
    half_width: dict[tuple[str, int], float]

    @property
    def balanced(self) -> bool:
        return len(set(self.n.values())) == 1

    def summary_line(self) -> str:
        hw, ns = sorted(self.half_width.values()), sorted(self.n.values())
        hw_text = f"±{hw[0]:.4f}" if self.balanced else f"±{hw[0]:.4f} to ±{hw[-1]:.4f}"
        n_text = f"{ns[0]}" if self.balanced else f"{ns[0]} to {ns[-1]} (per combination)"
        return (f"interaction plot CI: {hw_text}, t={self.t:.4f}, MS_E={self.ms_e:.6g}, "
                f"df_E={self.df_e:g}, n={n_text} (model: {self.model}, {self.formula})")


def interaction_ci(df: pd.DataFrame, raw: ModelResult, level: float = 0.95) -> InteractionCI:
    """CI half-widths for the interaction plot from the raw GLM (MS_E, df_E, n of the fitted rows)."""
    if raw.name != "raw" or raw.response != RESPONSE:
        raise ValueError(f"interaction CI needs the raw GLM on {RESPONSE}, got {raw.name}/{raw.response}")
    t = float(stats.t.ppf(1 - (1 - level) / 2, raw.df_resid))
    fitted_rows = df.loc[raw.resid.index]
    counts = fitted_rows.groupby([fitted_rows["lr"].astype(str), fitted_rows["effective_batch"].astype(int)]
                                 ).size()
    n = {(str(lr), int(bs)): int(c) for (lr, bs), c in counts.items() if c > 0}
    half = {k: t * float(np.sqrt(raw.mse / v)) for k, v in n.items()}
    return InteractionCI("raw", model_formula(RESPONSE), t, raw.mse, raw.df_resid, n, half)


# --------------------------------------------------------------------------- recommendation
@dataclass
class Recommendation:
    best: str
    tied: list[str]
    basis: str
    text: str


def recommend(df: pd.DataFrame, primary: ModelResult, post: PostHoc, alpha: float,
              cell_order: list[str], level_orders: dict[str, list]) -> Recommendation:
    """Interaction first, then main effects, then ties; ties go to the highest mean chrF++."""
    cell_means = df.groupby("cell", observed=True)[RESPONSE].mean().reindex(cell_order).dropna()
    significant = primary.significant_terms(alpha)
    lines: list[str] = []
    if INTERACTION in significant:
        best = str(cell_means.idxmax())
        tied = [c for c in cell_order if c in tied_with(post.tables["cells"], best)]
        basis = "interaction"
        lines.append(f"The lr x effective_batch interaction is significant "
                     f"(p = {primary.anova.loc[INTERACTION, 'p']:.4g}), so combinations are compared "
                     "directly (Tukey on the 9 cell means).")
    else:
        lines.append(f"The lr x effective_batch interaction is not significant "
                     f"(p = {primary.anova.loc[INTERACTION, 'p']:.4g}); main effects are interpreted.")
        allowed: dict[str, list[str]] = {}
        for factor in ("lr", "effective_batch"):
            level_means = df.groupby(df[factor].astype(str))[RESPONSE].mean()
            levels = [str(v) for v in level_orders[factor] if str(v) in level_means.index]
            p = primary.anova.loc[factor, "p"]
            if factor in significant:
                best_level = str(level_means[levels].idxmax())
                allowed[factor] = [lv for lv in levels if lv == best_level
                                   or lv in tied_with(post.tables[factor], best_level)]
                lines.append(f"{factor} is significant (p = {p:.4g}); best level {best_level}, "
                             f"not distinguishable from it: {', '.join(allowed[factor])}.")
            else:
                allowed[factor] = levels
                lines.append(f"{factor} is not significant (p = {p:.4g}); all levels are tied.")
        candidates = [c for c in cell_order if c in cell_means.index
                      and c in {cell_label(lr, int(bs)) for lr in allowed["lr"]
                                for bs in allowed["effective_batch"]}]
        best = str(cell_means[candidates].idxmax())
        tied = [c for c in candidates if c != best]
        basis = "main effects"
    lines.append(f"Recommended combination (highest mean {RESPONSE} among the statistically best): "
                 f"{best} (mean {cell_means[best]:.4f}).")
    if tied:
        how = (f"Tukey, alpha = {alpha}" if post.tables
               else f"no significant effect at alpha = {alpha}, so no Tukey test")
        lines.append(f"Statistically tied with it ({how}): "
                     + "; ".join(f"{c} (mean {cell_means[c]:.4f})" for c in tied) + ".")
    else:
        lines.append("No other combination is statistically tied with it.")
    return Recommendation(best=best, tied=tied, basis=basis, text="\n".join(lines))
