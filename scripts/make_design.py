"""Write results/doe/design.csv: 3x3 factorial in 5 blocks (seeds), order randomised within blocks.

Usage: uv run python scripts/make_design.py [--config configs/doe.yaml]
"""
from __future__ import annotations

import argparse
from collections import Counter

from offline_translator.doe import load_doe_config, make_design, write_design_csv


def main(config_path: str) -> None:
    cfg = load_doe_config(config_path)
    rows = make_design(cfg)
    write_design_csv(rows, cfg.design_csv)

    per_block = Counter(r.run.block for r in rows)
    print(f"wrote {cfg.design_csv}: {len(rows)} runs, rng_seed={cfg.rng_seed}, "
          f"n_train_examples={cfg.n_train_examples:,}")
    print("runs per block: " + ", ".join(f"{b}: {n}" for b, n in sorted(per_block.items())))
    for r in rows:
        print(f"  {r.global_order:2d}  block {r.run.block}  #{r.order_in_block}  {r.run.run_id:<16} "
              f"grad_accum={r.run.grad_accum:<2d} steps={r.run.total_steps}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/doe.yaml")
    main(p.parse_args().config)
