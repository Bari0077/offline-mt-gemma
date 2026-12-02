"""Write a synthetic results file with the real results.csv schema (for developing the analysis).

45 rows from the real design (configs/doe.yaml), an lr x batch interaction, a small block effect and
noise (SD 0.15). Never writes results.csv.

Usage: uv run python scripts/make_fake_results.py [--out results/doe/fake_results.csv] [--seed 3]
                                                  [--n-diverged 0] [--config configs/doe.yaml]
"""
from __future__ import annotations

import argparse

from offline_translator.analysis.fake import DEFAULT_SEED, make_fake_rows, write_fake_results
from offline_translator.doe import load_doe_config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/doe/fake_results.csv")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-diverged", type=int, default=0,
                   help="mark this many lr=1e-3 runs as diverged (tests the sensitivity analysis)")
    p.add_argument("--config", default="configs/doe.yaml")
    args = p.parse_args(argv)
    rows = make_fake_rows(load_doe_config(args.config), seed=args.seed, n_diverged=args.n_diverged)
    try:
        path = write_fake_results(rows, args.out)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    print(f"wrote {path}: {len(rows)} rows (seed {args.seed}, {args.n_diverged} diverged)")


if __name__ == "__main__":
    main()
