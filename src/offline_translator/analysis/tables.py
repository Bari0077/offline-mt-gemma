"""Descriptive tables and booktabs LaTeX output (no jinja2 needed)."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from offline_translator.analysis.data import DIRECTION_COLUMNS, RESPONSE, DesignSpec, cell_label

_LATEX_ESCAPES = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#",
                  "$": r"\$", "{": r"\{", "}": r"\}"}


def raw_table(df: pd.DataFrame, spec: DesignSpec) -> pd.DataFrame:
    """9 combinations x blocks of the response, with mean and SD per combination."""
    wide = df.pivot_table(index=["lr", "effective_batch"], columns="block", values=RESPONSE,
                          observed=False, aggfunc="first")
    wide = wide.reindex(pd.MultiIndex.from_product([spec.lr_labels, spec.batch_levels],
                                                   names=["lr", "effective_batch"]))
    wide.columns = [f"block {b}" for b in wide.columns]
    blocks = wide.columns.tolist()
    wide["mean"] = wide[blocks].mean(axis=1)
    wide["sd"] = wide[blocks].std(axis=1, ddof=1)
    return wide.reset_index()


def cell_descriptives(df: pd.DataFrame, spec: DesignSpec) -> pd.DataFrame:
    g = df.groupby(["lr", "effective_batch"], observed=False)[RESPONSE]
    out = g.agg(n="count", mean="mean", sd="std", min="min", max="max")
    out = out.reindex(pd.MultiIndex.from_product([spec.lr_labels, spec.batch_levels],
                                                 names=["lr", "effective_batch"]))
    return out.reset_index()


def level_descriptives(df: pd.DataFrame, spec: DesignSpec) -> pd.DataFrame:
    rows = []
    for factor, levels in (("lr", spec.lr_labels), ("effective_batch", spec.batch_levels)):
        for level in levels:
            y = df.loc[df[factor] == level, RESPONSE]
            rows.append({"factor": factor, "level": str(level), "n": int(y.count()),
                         "mean": y.mean(), "sd": y.std(ddof=1)})
    return pd.DataFrame(rows)


def direction_means(df: pd.DataFrame, spec: DesignSpec) -> pd.DataFrame:
    """Secondary table: mean chrF++ per direction for each combination."""
    out = df.groupby(["lr", "effective_batch"], observed=False)[[*DIRECTION_COLUMNS, RESPONSE]].mean()
    out = out.reindex(pd.MultiIndex.from_product([spec.lr_labels, spec.batch_levels],
                                                 names=["lr", "effective_batch"]))
    return out.reset_index()


def assumptions_table(models: dict) -> pd.DataFrame:
    rows = []
    for name, m in models.items():
        rows.append({"model": name, "response": m.response, "shapiro_p": m.shapiro_p,
                     "levene_mean_p": m.levene_p["mean"], "levene_median_p": m.levene_p["median"]})
    return pd.DataFrame(rows)


def anova_frame(model) -> pd.DataFrame:
    t = model.anova.copy()
    t["df"] = t["df"].round().astype(int)
    t.index.name = "term"
    return t.reset_index()


# --------------------------------------------------------------------------- LaTeX
def latex_escape(text: str) -> str:
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def _fmt(value: object, digits: int) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "--"
        if value != 0 and abs(value) < 10 ** (-digits):
            return f"{value:.2e}"
        if float(value).is_integer() and abs(value) < 1e6 and digits == 0:
            return str(int(value))
        return f"{value:.{digits}f}"
    return latex_escape(str(value))


def to_booktabs(df: pd.DataFrame, caption: str, label: str, digits: int = 3) -> str:
    """A booktabs table; text columns left-aligned, numbers right-aligned."""
    align = "".join("l" if df[c].dtype == object else "r" for c in df.columns)
    header = " & ".join(latex_escape(str(c)) for c in df.columns) + r" \\"
    body = [" & ".join(_fmt(v.item() if hasattr(v, "item") else v, digits) for v in row) + r" \\"
            for row in df.itertuples(index=False)]
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", rf"\begin{{tabular}}{{{align}}}", r"\toprule", header,
        r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
        rf"\caption{{{latex_escape(caption)}}}", rf"\label{{{label}}}", r"\end{table}", ""])


def write_table(df: pd.DataFrame, out_dir: Path, stem: str, caption: str, digits: int = 3) -> None:
    """Write `<stem>.tex` (booktabs) and `<stem>.csv` (full precision)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = df.copy()
    for c in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c]):
            frame[c] = frame[c].astype(str).astype(object)
    (out_dir / f"{stem}.tex").write_text(to_booktabs(frame, caption, f"tab:{stem}", digits),
                                         encoding="utf-8")
    df.to_csv(out_dir / f"{stem}.csv", index=False)


def cell_order(spec: DesignSpec) -> list[str]:
    return [cell_label(lr, b) for lr in spec.lr_labels for b in spec.batch_levels]
