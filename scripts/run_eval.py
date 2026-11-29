"""Evaluate an engine on FLORES+ in all four directions: chrF++, BLEU and speed.

Thin CLI wrapper around `offline_translator.evaluation`; flags, defaults and outputs are the M1 ones.
The M1 split loader stays here on purpose: the package itself only ever loads FLORES+ dev.

Examples:
  uv run python scripts/run_eval.py --engine marian --name marian --limit 100
  uv run python scripts/run_eval.py --engine gemma --name gemma_zeroshot --limit 100
  uv run python scripts/run_eval.py --engine gemma --adapter runs/pilot_50k/final_adapter --name gemma_pilot
  uv run python scripts/run_eval.py --engine gemma --model runs/medium_250k/merged --name final --split devtest
"""
from __future__ import annotations

import argparse

from datasets import load_dataset

from offline_translator.common import FLORES_CODES, MODEL_ID
from offline_translator.engines import Engine, GemmaEngine, MarianEngine
from offline_translator.evaluation import evaluate_engine


def load_flores(lang: str, split: str) -> list[str]:
    """FLORES+ sentences sorted by id so all languages are aligned."""
    ds = load_dataset("openlanguagedata/flores_plus", FLORES_CODES[lang], split=split).sort("id")
    return list(ds["text"])


def main(args: argparse.Namespace) -> None:
    engine: Engine = (MarianEngine() if args.engine == "marian"
                      else GemmaEngine(args.model, args.adapter))
    evaluate_engine(engine, lambda lang: load_flores(lang, args.split), args.name, args.split,
                    limit=args.limit, batch_size=args.batch_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=["gemma", "marian"], default="gemma")
    p.add_argument("--model", default=MODEL_ID, help="HF id or path to a merged model")
    p.add_argument("--adapter", default=None, help="LoRA adapter or checkpoint dir")
    p.add_argument("--name", required=True, help="label for the results folder")
    p.add_argument("--split", choices=["dev", "devtest"], default="dev")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    main(p.parse_args())
