"""Run the M2 Design of Experiments: one child process per run (see docs/M2_PLAN.md).

  uv run python scripts/run_doe.py --dry-run      # ~20 steps, 50 dev sentences: pipeline test (~6 min)
  uv run python scripts/run_doe.py --smoke        # lr 1e-3 at batch 16 and 64, full length; size table
  uv run python scripts/run_doe.py                # the 45 design runs (resumable)
  uv run python scripts/run_doe.py --only b3_lr3e-4_bs32
  uv run python scripts/run_doe.py --size-table   # re-print the training-size table from smoke.csv

Never started by Claude Code: run it yourself in tmux (with caffeinate).
"""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

import argparse
import hashlib
import sys
from pathlib import Path

from offline_translator.doe import (DesignRow, DoeConfig, extra_rows, format_size_table,
                                    load_doe_config, make_design, parse_config_arg, predict_sizes,
                                    read_design_csv, size_basis)
from offline_translator.runner import Context, git_sha, log_to_mlflow, make_mode, read_csv, run_rows

DEFAULT_CONFIGS = ["1e-3:16", "1e-3:64"]


def check_subset(cfg: DoeConfig) -> None:
    """The training file must exist, match results/doe/subset_sha256.txt and have the right size."""
    train, sha_file = Path(cfg.train_file), Path(cfg.sha256_file)
    if not train.exists() or not sha_file.exists():
        raise SystemExit(f"missing {train} or {sha_file}: run scripts/make_subset.py first")
    expected = sha_file.read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(train.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"{train} sha256 {actual} does not match {sha_file} ({expected})")
    with train.open("rb") as f:
        lines = sum(1 for _ in f)
    if lines != cfg.n_train_examples:
        raise SystemExit(f"{train} has {lines} lines, configs/doe.yaml implies {cfg.n_train_examples} "
                         "(pairs_per_lp changed? re-run scripts/make_subset.py)")


def design_rows(cfg: DoeConfig, only: str | None) -> list[DesignRow]:
    path = Path(cfg.design_csv)
    if not path.exists():
        raise SystemExit(f"missing {path}: run scripts/make_design.py first")
    rows = read_design_csv(path, cfg.n_train_examples)
    if rows != make_design(cfg):
        raise SystemExit(f"{path} does not match configs/doe.yaml: re-run scripts/make_design.py")
    if only:
        rows = [r for r in rows if r.run.run_id == only]
        if not rows:
            raise SystemExit(f"--only {only}: no such run_id in {path}")
    return rows


def print_size_table(smoke_csv: Path) -> None:
    rows = read_csv(smoke_csv)
    if not rows:
        print(f"no smoke results in {smoke_csv}")
        return
    basis = size_basis(rows)
    print("\nTRAINING-SIZE TABLE (from " + str(smoke_csv) + ")\n")
    print(format_size_table(basis, predict_sizes(basis)))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/doe.yaml")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="pipeline test: ~20 steps, 50 dev sentences")
    group.add_argument("--smoke", action="store_true", help="full-length runs of --configs, seed from config")
    group.add_argument("--size-table", action="store_true", help="print the size table from smoke.csv")
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, metavar="LR:BATCH",
                   help="smoke / dry-run configurations (default: 1e-3:16 1e-3:64)")
    p.add_argument("--only", default=None, metavar="RUN_ID", help="run one design row only")
    p.add_argument("--timeout-min", type=float, default=None,
                   help="override runner.timeout_min from the config (default: config value)")
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--allow-dirty", action="store_true",
                   help="run the design although src/, scripts/ or configs/ have uncommitted changes")
    args = p.parse_args(argv)

    cfg = load_doe_config(args.config)
    mode_name = "dry_run" if args.dry_run else "smoke" if args.smoke or args.size_table else "doe"
    mode = make_mode(mode_name, cfg)
    if args.size_table:
        print_size_table(mode.results_csv)
        return 0
    if args.only and mode_name != "doe":
        p.error("--only applies to design runs only")

    check_subset(cfg)
    sha = git_sha()
    if mode_name == "doe":
        if sha.endswith("-dirty") and not args.allow_dirty:
            raise SystemExit("uncommitted changes in src/, scripts/ or configs/: commit (and tag) first")
        rows = design_rows(cfg, args.only)
    else:
        configs = [parse_config_arg(c) for c in args.configs]
        prefix = "dry" if mode_name == "dry_run" else "smoke"
        rows = extra_rows(prefix, configs, cfg.smoke_seed, cfg.n_train_examples)
        if mode_name == "dry_run":                      # a pipeline test always starts fresh
            mode.results_csv.unlink(missing_ok=True)
            mode.failures_csv.unlink(missing_ok=True)

    timeout_min = args.timeout_min if args.timeout_min is not None else cfg.timeout_min
    print(f"mode={mode_name}  runs={len(rows)}  git={sha}  timeout={timeout_min:g} min  "
          f"retries={args.max_retries}  results={mode.results_csv}  mlflow={mode.experiment}")
    ctx = Context(cfg=cfg, mode=mode, git_sha=sha, timeout_s=timeout_min * 60,
                  max_retries=args.max_retries, mlflow_logger=log_to_mlflow)
    missing = run_rows(ctx, rows)
    if mode_name == "smoke":
        print_size_table(mode.results_csv)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
