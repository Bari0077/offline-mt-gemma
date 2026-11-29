"""Zero-shot Gemma 3 270M and OPUS-MT Marian on the full FLORES+ dev set (M1 decoding settings).

Same prompt, metrics and dev loader as the DoE. Writes results/baselines/dev.csv
(per-sentence outputs stay local in results/baselines/hyps/, gitignored).

  uv run python scripts/eval_baselines.py
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")       # before torch is imported

import argparse
import csv
import gc
import time
from pathlib import Path

from offline_translator.common import MODEL_ID
from offline_translator.data import load_flores_dev_set
from offline_translator.engines import GemmaEngine, MarianEngine
from offline_translator.evaluation import EVAL_BATCH_SIZE, MAX_NEW_TOKENS, SCORE_COLUMNS, score_dev

SYSTEMS = ["gemma_zeroshot", "opus_mt_marian"]
COLUMNS = ["system", "n_per_direction", *SCORE_COLUMNS, "eval_seconds", "chrf_signature",
           "bleu_signature"]


def make_engine(system: str):  # noqa: ANN201
    if system == "gemma_zeroshot":
        return GemmaEngine(MODEL_ID, max_new_tokens=MAX_NEW_TOKENS)      # greedy, M1 prompt
    if system == "opus_mt_marian":
        return MarianEngine()                                           # beam 4, as in M1
    raise ValueError(system)


def main(out: str, systems: list[str], limit: int | None) -> None:
    dev = load_flores_dev_set()
    rows = []
    for system in systems:
        print(f"\n=== {system}", flush=True)
        t0 = time.time()
        engine = make_engine(system)
        result = score_dev(engine, dev, limit=limit, batch_size=EVAL_BATCH_SIZE,
                           hyp_dir=Path(out).parent / "hyps" / system)
        rows.append({"system": system, "n_per_direction": result.scores[0].n, **result.columns(),
                     "eval_seconds": round(time.time() - t0, 1),
                     "chrf_signature": result.chrf_signature, "bleu_signature": result.bleu_signature})
        for s in result.scores:
            print(f"  {s.key}: chrF++ {s.chrf:.2f}  BLEU {s.bleu:.2f}  copy {s.copy_rate:.3f}  "
                  f"{s.ms_per_sentence:.0f} ms/sentence", flush=True)
        del engine
        gc.collect()

    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {path}")
    for r in rows:
        print(f"  {r['system']}: chrf_mean {r['chrf_mean']}  bleu_mean {r['bleu_mean']}  "
              f"copy_rate_mean {r['copy_rate_mean']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/baselines/dev.csv")
    p.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    p.add_argument("--limit", type=int, default=None, help="first N sentences per direction (testing only)")
    a = p.parse_args()
    main(a.out, a.systems, a.limit)
