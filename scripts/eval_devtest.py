"""FLORES+ devtest evaluation (reporting only; see the devtest protocol in docs/M2_PLAN.md).

The ONLY script allowed to load FLORES+ devtest (1,012 sentences per language). Order:
  uv run python scripts/eval_devtest.py --system zeroshot --confirm-test-set
  uv run python scripts/eval_devtest.py --system marian --confirm-test-set
  uv run python scripts/eval_devtest.py --system adapter --adapter runs/final/<run_id>/adapter --confirm-test-set

Refuses uncommitted changes and a second evaluation of the same system / adapter hash (unless --force,
which is logged). Appends to results/devtest/devtest_scores.csv and results/devtest/eval_log.csv;
per-sentence outputs stay in results/devtest/hyps/ (gitignored). Never started by Claude Code.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")       # before torch is imported
os.environ.setdefault("SACREBLEU_SEED", "12345")

import argparse
import sys

from offline_translator.devtest_eval import SYSTEMS, Deps, Request, evaluate
from offline_translator.runner import git_sha


def summary(result: dict) -> str:
    lines = []
    for r in result["rows"]:
        if r["group_type"] != "all":
            continue
        if r["comparison"] == "none":
            lines.append(f"  {r['direction']:<6} {r['metric']:<9} {r['score']:>8.4f}  "
                         f"95% CI [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
        else:
            lines.append(f"  {r['direction']:<6} {r['metric']:<9} {r['comparison']:<12} delta {r['delta']:>+8.4f}  "
                         f"p = {r['p_value']:.4f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None, deps: Deps | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=SYSTEMS)
    p.add_argument("--adapter", default=None, help="adapter folder (required for --system adapter)")
    p.add_argument("--confirm-test-set", action="store_true",
                   help="required: confirms that FLORES+ devtest may be loaded (reporting only)")
    p.add_argument("--force", action="store_true", help="evaluate a system / adapter hash again (logged)")
    args = p.parse_args(argv)
    if (args.system == "adapter") != (args.adapter is not None):
        p.error("--adapter is required for --system adapter and only allowed there")
    if not args.confirm_test_set:
        print("REFUSED: FLORES+ devtest is the held-out test set. Add --confirm-test-set to evaluate "
              "(nothing was loaded or logged).")
        return 2

    deps = deps or Deps(git_sha=git_sha)
    result = evaluate(Request(args.system, args.adapter, args.force), deps)
    entry = result["entry"]
    print(f"\n{entry['eval_id']}  git {entry['git_sha']}  {entry['n_per_direction']} sentences per direction")
    print(summary(result))
    print(f"\nappended to {deps.out_dir / 'devtest_scores.csv'} and {deps.out_dir / 'eval_log.csv'}; "
          f"outputs in {entry['hyps_dir']} (never commit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
