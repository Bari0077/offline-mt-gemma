"""Stage F: learning curve with the DoE-selected combination (see docs/M2_PLAN.md, configs/final.yaml).

  uv run python scripts/run_final.py --dry-run     # print steps, warm-up, estimated time, timeout; runs nothing
  uv run python scripts/run_final.py               # the 3 runs, smallest first (resumable)
  uv run python scripts/run_final.py --only final_n25600_lr3e-4_bs16_s1
  uv run python scripts/run_final.py --report      # fallback.csv + learning-curve figure (no model)

One child process per run (the DoE child, unchanged): train -> validation loss -> full FLORES+ dev
evaluation -> adapter saved in runs/final/<run_id>/adapter/. Rows go to results/final/learning_curve.csv
with the results.csv schema. Never started by Claude Code: run it yourself in tmux (with caffeinate).
"""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

import argparse
import sys
from pathlib import Path

from offline_translator.doe import format_lr
from offline_translator.final import (FinalConfig, check_clean, check_subsets, doe_rows_for,
                                      estimate_runs, final_rows, format_estimates, load_doe,
                                      load_doe_results, load_final_config, run_doe_config)
from offline_translator.final_report import (doe_point, fallback_rows, learning_curve_figure,
                                             write_fallback_csv)
from offline_translator.runner import (Context, check_code_version, git_sha, log_to_mlflow, read_csv,
                                       run_rows)


def report(cfg: FinalConfig) -> int:
    final = read_csv(cfg.mode().results_csv)
    if not any(r.get("status") == "ok" for r in final):
        print(f"WARNING: no successful run in {cfg.results_csv} yet; the figure shows the DoE point only")
    rows = fallback_rows(final, read_csv(Path(cfg.baselines)))
    write_fallback_csv(rows, cfg.fallback_csv)
    print(f"wrote {cfg.fallback_csv} ({len(rows)} rows)\n")
    print(f"{'run_id':<34} {'direction':<9} {'final':>7} {'zero-shot':>9} {'Marian':>7} {'gap closed':>10}")
    for r in rows:
        print(f"{r['run_id']:<34} {r['direction']:<9} {r['chrf_final']:>7.2f} {r['chrf_zeroshot']:>9.2f} "
              f"{r['chrf_marian']:>7.2f} {r['gap_closed']:>10.3f}")

    doe = doe_rows_for(load_doe_results(load_doe(cfg)), cfg.lr, cfg.effective_batch)
    point = doe_point(doe)
    title = (f"Gemma 3 270M + LoRA, lr {format_lr(cfg.lr)}, effective batch {cfg.effective_batch}\n"
             "chrF++ on full FLORES+ dev")
    learning_curve_figure(final, point, cfg.figure, title)
    print(f"\nDoE point at {point.n_train_examples:,}: mean {point.mean:.3f} ± {point.sd:.3f} "
          f"(SD, {point.n_seeds} seeds), seed 1 {point.seed1_chrf}")
    print(f"wrote {cfg.figure}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/final.yaml")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="print steps and estimated time; run nothing")
    group.add_argument("--report", action="store_true", help="write fallback.csv and the learning-curve figure")
    group.add_argument("--only", default=None, metavar="RUN_ID", help="run one size only")
    p.add_argument("--max-retries", type=int, default=2)
    args = p.parse_args(argv)

    cfg = load_final_config(args.config)
    if args.report:
        return report(cfg)

    doe = load_doe(cfg)
    estimates, note = estimate_runs(cfg, load_doe_results(doe))
    print(format_estimates(estimates, note))
    if args.dry_run:
        print("\ndry run: nothing started")
        return 0

    sha = git_sha()
    check_clean(sha)
    shas = check_subsets(cfg)
    rows = final_rows(cfg)
    if args.only:
        rows = [r for r in rows if r.run.run_id == args.only]
        if not rows:
            raise SystemExit(f"--only {args.only}: no such run_id (see --dry-run)")
    mode = cfg.mode()
    timeouts = {e.run_id: e.timeout_min for e in estimates}
    print(f"\nmode=final  runs={len(rows)}  git={sha}  results={mode.results_csv}  mlflow={mode.experiment}")
    for n, digest in shas.items():
        print(f"  subset {cfg.train_file(n)}  sha256 {digest}")

    missing: list[str] = []
    for row in rows:
        n = row.run.n_train_examples
        ctx = Context(cfg=run_doe_config(doe, cfg, n), mode=mode, git_sha=sha,
                      timeout_s=timeouts[row.run.run_id] * 60, max_retries=args.max_retries,
                      mlflow_logger=log_to_mlflow)
        check_code_version(ctx)            # never mix code versions in learning_curve.csv
        missing += run_rows(ctx, [row])
    if missing:
        print(f"WARNING: still missing after retries: {missing}. Re-run this command to try again.")
        return 1
    print("All runs complete. Next: uv run python scripts/run_final.py --report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
