"""Scoring translations: chrF++, BLEU, copy rate, and the M1 four-direction evaluation loop."""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sacrebleu.metrics import BLEU, CHRF

from offline_translator.common import DIRECTIONS, normalize

if TYPE_CHECKING:                      # keep this module light (no torch import)
    from offline_translator.engines import Engine

MAX_NEW_TOKENS = 256                   # M1 GemmaEngine default
EVAL_BATCH_SIZE = 16                   # M1 run_eval default
METRICS = ("chrf", "bleu", "copy_rate")
DIRECTION_KEYS = [f"{s}_{t}" for s, t in DIRECTIONS]          # en_es, es_en, en_fr, fr_en
SCORE_COLUMNS = [f"{m}_{k}" for m in METRICS for k in [*DIRECTION_KEYS, "mean"]]


def make_metrics() -> tuple[CHRF, BLEU]:
    """chrF++ (word_order=2) and BLEU with sacreBLEU defaults."""
    return CHRF(word_order=2), BLEU()


def copy_rate(sources: list[str], hypotheses: list[str]) -> float:
    """Share of outputs whose normalised text equals the normalised source ("output = source")."""
    if len(sources) != len(hypotheses):
        raise ValueError("sources and hypotheses differ in length")
    if not sources:
        return 0.0
    copies = sum(normalize(s) == normalize(h) for s, h in zip(sources, hypotheses))
    return copies / len(sources)


def evaluate_engine(engine: "Engine", load_texts: Callable[[str], list[str]], name: str, split: str,
                    limit: int | None = None, batch_size: int = 16,
                    results_root: Path = Path("results")) -> dict:
    """M1 `run_eval.py` procedure: translate the four directions, score, print, write summary.json.

    `load_texts(lang)` returns the aligned sentences of one language for `split`.
    """
    chrf, bleu = make_metrics()
    out_dir = results_root / name / split
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for src, tgt in DIRECTIONS:
        srcs, refs = load_texts(src), load_texts(tgt)
        assert len(srcs) == len(refs), f"FLORES+ {src}/{tgt} not aligned"
        if limit:
            srcs, refs = srcs[:limit], refs[:limit]

        t0 = time.perf_counter()
        hyps = engine.translate(srcs, src, tgt, batch_size=batch_size)
        elapsed = time.perf_counter() - t0

        row = {
            "direction": f"{src}-{tgt}",
            "n": len(srcs),
            "chrF++": round(chrf.corpus_score(hyps, [refs]).score, 2),
            "BLEU": round(bleu.corpus_score(hyps, [refs]).score, 2),
            "ms_per_sentence_batched": round(1000 * elapsed / len(srcs), 1),
        }
        rows.append(row)
        (out_dir / f"{src}-{tgt}.hyp.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")

        print(f"\n=== {src}->{tgt}: {row}")
        for s, h, r in list(zip(srcs, hyps, refs))[:3]:
            print(f"  SRC: {s}\n  HYP: {h}\n  REF: {r}\n")

    summary = {
        "name": name,
        "split": split,
        "results": rows,
        "chrF_signature": str(chrf.get_signature()),
        "BLEU_signature": str(bleu.get_signature()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    cols = list(rows[0].keys())
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print(f"\nchrF++ signature: {summary['chrF_signature']}")
    print(f"BLEU signature:   {summary['BLEU_signature']}")
    return summary


@dataclass(frozen=True)
class DirectionScore:
    key: str                       # e.g. "en_es"
    n: int
    chrf: float
    bleu: float
    copy_rate: float
    ms_per_sentence: float
    failed: bool = False           # generation failed (only tolerated for diverged runs)


@dataclass(frozen=True)
class DevResult:
    scores: list[DirectionScore]
    chrf_signature: str
    bleu_signature: str

    @property
    def failed_directions(self) -> list[str]:
        return [s.key for s in self.scores if s.failed]

    def columns(self) -> dict[str, float]:
        """chrf_/bleu_/copy_rate_ per direction and their mean over the four directions."""
        cols: dict[str, float] = {}
        for metric in METRICS:
            values = [getattr(s, metric) for s in self.scores]
            for s, v in zip(self.scores, values):
                cols[f"{metric}_{s.key}"] = round(v, 4)
            cols[f"{metric}_mean"] = round(sum(values) / len(values), 4)
        return {c: cols[c] for c in SCORE_COLUMNS}

    @classmethod
    def all_failed(cls, n: int) -> "DevResult":
        chrf, bleu = make_metrics()
        scores = [DirectionScore(k, n, 0.0, 0.0, math.nan, math.nan, failed=True)
                  for k in DIRECTION_KEYS]
        return cls(scores, str(chrf.get_signature()), str(bleu.get_signature()))


def score_dev(engine: "Engine", dev: dict[str, list[str]], limit: int | None = None,
              batch_size: int = EVAL_BATCH_SIZE, tolerate_errors: bool = False,
              hyp_dir: Path | None = None) -> DevResult:
    """Translate and score the four directions on aligned dev sentences.

    With `tolerate_errors` (diverged runs only) a direction whose generation raises gets
    chrF = 0, BLEU = 0 and copy rate = NaN instead of stopping the evaluation.
    """
    chrf, bleu = make_metrics()
    scores: list[DirectionScore] = []
    for (src, tgt), key in zip(DIRECTIONS, DIRECTION_KEYS):
        srcs, refs = dev[src], dev[tgt]
        if len(srcs) != len(refs):
            raise ValueError(f"{src}/{tgt} not aligned")
        if limit:
            srcs, refs = srcs[:limit], refs[:limit]
        t0 = time.perf_counter()
        try:
            hyps = engine.translate(srcs, src, tgt, batch_size=batch_size)
        except Exception as exc:  # noqa: BLE001 - only swallowed for diverged runs
            if not tolerate_errors:
                raise
            print(f"generation failed for {src}->{tgt} (diverged run): {exc!r}")
            scores.append(DirectionScore(key, len(srcs), 0.0, 0.0, math.nan, math.nan, failed=True))
            continue
        elapsed = time.perf_counter() - t0
        if len(hyps) != len(srcs):
            raise ValueError(f"{src}->{tgt}: {len(hyps)} outputs for {len(srcs)} sources")
        scores.append(DirectionScore(
            key, len(srcs),
            chrf=chrf.corpus_score(hyps, [refs]).score,
            bleu=bleu.corpus_score(hyps, [refs]).score,
            copy_rate=copy_rate(srcs, hyps),
            ms_per_sentence=1000 * elapsed / len(srcs)))
        if hyp_dir is not None:          # local only (runs/ and results/**/*.txt are gitignored)
            hyp_dir.mkdir(parents=True, exist_ok=True)
            (hyp_dir / f"{src}-{tgt}.hyp.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    return DevResult(scores, str(chrf.get_signature()), str(bleu.get_signature()))
