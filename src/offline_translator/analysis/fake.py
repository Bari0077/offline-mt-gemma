"""Synthetic results with the real results.csv schema, for developing and testing the analysis."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from offline_translator.doe import RESULT_COLUMNS, DoeConfig, format_lr, make_design
from offline_translator.evaluation import DIRECTION_KEYS

FORBIDDEN_NAME = "results.csv"
DEFAULT_SEED = 3                    # raw-model assumptions hold for this seed
BASE_CHRF = 46.0
NOISE_SD = 0.15
BLOCK_SD = 0.10
LR_EFFECT = {1e-4: -1.2, 3e-4: 0.6, 1e-3: 0.6}
BATCH_EFFECT = {16: 0.1, 32: 0.1, 64: -0.2}
# lr x batch: lr 1e-3 suffers at small batches and profits at large ones; 1e-4 the other way round.
INTERACTION = {(1e-3, 16): -0.9, (1e-3, 32): 0.2, (1e-3, 64): 0.7,
               (1e-4, 16): 0.4, (1e-4, 32): 0.0, (1e-4, 64): -0.4}
DIRECTION_OFFSET = {"en_es": -2.0, "es_en": 3.5, "en_fr": -4.0, "fr_en": 2.5}
START = datetime.fromisoformat("2026-11-30T20:00:00+01:00")


def expected_chrf(lr: float, batch: int) -> float:
    return BASE_CHRF + LR_EFFECT[lr] + BATCH_EFFECT[batch] + INTERACTION.get((lr, batch), 0.0)


def make_fake_rows(cfg: DoeConfig, seed: int = DEFAULT_SEED, n_diverged: int = 0) -> list[dict]:
    """One row per design run, in global order, with exactly RESULT_COLUMNS."""
    rng = np.random.default_rng(seed)
    design = make_design(cfg)
    block_effect = dict(zip(cfg.blocks, rng.normal(0, BLOCK_SD, len(cfg.blocks))))
    high_lr = [i for i, r in enumerate(design) if r.run.lr == max(cfg.learning_rates)]
    diverged_idx = set(rng.choice(high_lr, size=n_diverged, replace=False).tolist()) if n_diverged else set()
    t = START
    rows = []
    for i, d in enumerate(design):
        run = d.run
        diverged = i in diverged_idx
        target = expected_chrf(run.lr, run.effective_batch) + block_effect[run.block] \
            + rng.normal(0, NOISE_SD)
        if diverged:
            target = rng.uniform(5, 15)
        raw_dir = np.array([target + DIRECTION_OFFSET[k] + rng.normal(0, 0.3) for k in DIRECTION_KEYS])
        raw_dir += target - raw_dir.mean()
        chrf = {k: round(float(v), 4) for k, v in zip(DIRECTION_KEYS, raw_dir)}
        chrf_mean = round(float(np.mean(list(chrf.values()))), 4)
        bleu = {k: round(max(0.0, 0.45 * v - 1.0 + rng.normal(0, 0.3)), 4) for k, v in chrf.items()}
        copy = {k: round(float(rng.uniform(0, 0.004)), 4) for k in DIRECTION_KEYS}
        if diverged:
            failed = DIRECTION_KEYS[int(rng.integers(len(DIRECTION_KEYS)))]
            chrf[failed], bleu[failed], copy[failed] = 0.0, 0.0, float("nan")
            chrf_mean = round(float(np.mean(list(chrf.values()))), 4)
        sec_per_step = round(float(0.13 * run.effective_batch * (1 + rng.normal(0, 0.03))), 4)
        train_s = round(sec_per_step * run.total_steps, 2)
        load_s, val_s, eval_s = (round(float(v), 2) for v in
                                 (rng.normal(15, 1), rng.normal(30, 2), rng.normal(540, 15)))
        started = t
        t = t + timedelta(seconds=load_s + train_s + val_s + eval_s)
        row = {
            "run_id": run.run_id, "block": run.block, "seed": run.seed, "global_order": d.global_order,
            "lr": format_lr(run.lr), "effective_batch": run.effective_batch, "grad_accum": run.grad_accum,
            "n_train_examples": run.n_train_examples, "total_steps": run.total_steps,
            **{f"chrf_{k}": v for k, v in chrf.items()}, "chrf_mean": chrf_mean,
            **{f"bleu_{k}": v for k, v in bleu.items()},
            "bleu_mean": round(float(np.mean(list(bleu.values()))), 4),
            **{f"copy_rate_{k}": v for k, v in copy.items()},
            "copy_rate_mean": round(float(np.nanmean(list(copy.values()))), 4),
            "val_loss": float("nan") if diverged else round(2.1 - 0.02 * (chrf_mean - BASE_CHRF)
                                                            + float(rng.normal(0, 0.01)), 4),
            "sec_per_step": sec_per_step, "train_seconds": train_s, "eval_seconds": eval_s,
            "val_seconds": val_s, "load_seconds": load_s,
            "peak_rss_mb": round(float(rng.normal(3600, 50)), 1),
            "mps_driver_peak_mb": round(float(6000 + 140 * run.effective_batch + rng.normal(0, 100)), 1),
            "swap_start_mb": 0.0, "swap_end_mb": round(float(abs(rng.normal(0, 200))), 1),
            "diverged": diverged, "attempt": 1,
            "started_at": started.isoformat(), "finished_at": t.isoformat(),
            "git_sha": "fake", "status": "ok",
        }
        rows.append({c: row[c] for c in RESULT_COLUMNS})
    return rows


def write_fake_results(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    if path.name == FORBIDDEN_NAME:
        raise ValueError(f"refusing to write fake data to {path}: {FORBIDDEN_NAME} holds the real results")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path
