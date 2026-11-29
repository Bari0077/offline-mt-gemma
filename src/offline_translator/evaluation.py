"""Scoring translations: chrF++, BLEU, copy rate, and the M1 four-direction evaluation loop."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

from offline_translator.common import DIRECTIONS, normalize
from offline_translator.engines import Engine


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


def evaluate_engine(engine: Engine, load_texts: Callable[[str], list[str]], name: str, split: str,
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
