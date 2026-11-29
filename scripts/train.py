"""LoRA fine-tuning of Gemma 3 270M IT for en<->es and en<->fr (one adapter, four directions).

Thin CLI wrapper around `offline_translator.training`; flags and defaults are the M1 ones.

Smoke test: uv run python scripts/train.py --data-dir data/sft_50k --out-dir runs/smoke --max-steps 30 --eval-steps 15
Pilot:      uv run python scripts/train.py --data-dir data/sft_50k --out-dir runs/pilot_50k --eval-steps 500
Medium:     uv run python scripts/train.py --data-dir data/sft_250k --out-dir runs/medium_250k --eval-steps 2000
Resume:     same command + --resume

New options (off by default, so M1 behaviour is unchanged):
  --effective-batch N   set grad accumulation to N / --batch-size (e.g. --batch-size 4 --effective-batch 32)
  --warmup-ratio R      warm-up as a fraction of the optimiser steps (replaces --warmup-steps)
  --no-eval             no evaluation during training
  --no-checkpoints      no intermediate checkpoints (final adapter only)
"""
from __future__ import annotations

import os

# Must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")       # CPU fallback for missing MPS ops
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "gemma270m-translation")

import argparse

from offline_translator.config import TrainSettings, grad_accum_for
from offline_translator.training import train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/sft_50k")
    p.add_argument("--out-dir", default="runs/pilot_50k")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)      # effective batch = 32
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--eval-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", help="try on macOS 14+; faster if it works")
    p.add_argument("--resume", action="store_true")
    # New in M2 (defaults keep M1 behaviour)
    p.add_argument("--effective-batch", type=int, default=None,
                   help="overrides --grad-accum: grad accumulation = effective batch / batch size")
    p.add_argument("--warmup-ratio", type=float, default=None,
                   help="overrides --warmup-steps: warm-up as a fraction in (0, 1) of the optimiser steps")
    p.add_argument("--no-eval", action="store_true", help="no evaluation during training")
    p.add_argument("--no-checkpoints", action="store_true", help="save the final adapter only")
    return p


def settings_from_args(args: argparse.Namespace) -> TrainSettings:
    grad_accum = (grad_accum_for(args.effective_batch, args.batch_size)
                  if args.effective_batch is not None else args.grad_accum)
    if args.warmup_ratio is not None and not 0 < args.warmup_ratio < 1:
        raise SystemExit("--warmup-ratio must be in (0, 1)")
    return TrainSettings(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        max_steps=args.max_steps,
        max_train_samples=args.max_train_samples,
        batch_size=args.batch_size,
        grad_accum=grad_accum,
        lr=args.lr,
        warmup_steps=args.warmup_ratio if args.warmup_ratio is not None else args.warmup_steps,
        rank=args.rank,
        eval_steps=args.eval_steps,
        seed=args.seed,
        bf16=args.bf16,
        resume=args.resume,
        eval_during_training=not args.no_eval,
        save_checkpoints=not args.no_checkpoints,
    )


def main(args: argparse.Namespace) -> None:
    train(settings_from_args(args))


if __name__ == "__main__":
    main(build_parser().parse_args())
