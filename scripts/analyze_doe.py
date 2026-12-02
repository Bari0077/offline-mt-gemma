"""Analyse the DoE results (docs/M2_PLAN.md, "Analysis spec").

Blocked GLM chrf_mean ~ C(lr, Sum) * C(effective_batch, Sum) + C(block, Sum), type III ANOVA,
partial eta squared, Shapiro-Wilk and Levene (mean and median centre), log / HC3 fallbacks,
Tukey HSD with the GLM error variance, figures (PDF), booktabs tables (.tex + .csv), summary.txt
and a recommendation. Diverged runs stay in; a sensitivity analysis without them is added if any.

Usage: uv run python scripts/analyze_doe.py --input results/doe/results.csv --out results/doe/report
"""
from __future__ import annotations

import argparse
from pathlib import Path

from offline_translator.analysis.data import AnalysisInputError, DesignSpec, load_results
from offline_translator.analysis.pipeline import analyse
from offline_translator.analysis.stats import ALPHA, AnalysisConfig
from offline_translator.doe import load_doe_config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="results CSV (stage-D schema)")
    p.add_argument("--out", default="results/doe/report", help="output directory")
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--config", default="configs/doe.yaml", help="expected levels and blocks")
    args = p.parse_args(argv)

    cfg = AnalysisConfig(alpha=args.alpha)
    print(cfg.describe())
    print(f"  input           : {args.input}\n  output          : {args.out}\n")
    spec = DesignSpec.from_config(load_doe_config(args.config))
    try:
        df = load_results(args.input)
        result = analyse(df, spec, Path(args.out), cfg)
    except AnalysisInputError as e:
        raise SystemExit(f"error: {e}") from None
    print(result.summary.split("\n\n", 2)[2])     # configuration was printed above
    print(f"wrote {len(result.files)} files to {args.out}")


if __name__ == "__main__":
    main()
