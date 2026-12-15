"""LocalTranslationService: the real engines (Gemma 3 270M + LoRA, OPUS-MT Marian) on CPU in fp32.

Models come from MODELS_DIR (default ./models, written by scripts/export_models.py), local files only.
Gemma loads at start-up; each Marian direction loads on first use and stays in memory.
User text is never logged or put into an exception: logs carry counts only.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from offline_translator.app import segmenter
from offline_translator.app.contract import (EngineId, EngineInfo, ErrorCode, TranslationError,
                                             TranslationResult, validate_request)
from offline_translator.app.engines import SegmentEngine
from offline_translator.model_export import GEMMA_DIR, MANIFEST_NAME, MARIAN_PAIRS

log = logging.getLogger("offline_translator.app")

MODELS_DIR_ENV = "MODELS_DIR"
DEFAULT_MODELS_DIR = "models"
# Upper limit for ONE sentence, in source tokens: half of the 256-token output budget.
# A design choice, not a measured value.
MAX_SEGMENT_TOKENS = 128
ENGINE_LABELS = {EngineId.GEMMA: "Gemma 3 270M + LoRA", EngineId.MARIAN: "OPUS-MT Marian"}

LIMIT_MESSAGE = ("One sentence is too long or could not be translated completely. "
                 "Please shorten it or split it into shorter sentences.")
INTERNAL_MESSAGE = "The translation failed because of an internal error. Please try again."
EXPORT_HINT = "Run `uv run python scripts/export_models.py` or set MODELS_DIR."


class ServiceErrorCode(StrEnum):
    INTERNAL_ERROR = "internal_error"


class InternalTranslationError(TranslationError):
    """An unexpected failure. Fixed message; the original exception is not attached."""

    def __init__(self) -> None:
        super().__init__(ServiceErrorCode.INTERNAL_ERROR, INTERNAL_MESSAGE)  # type: ignore[arg-type]


class ModelsNotFoundError(RuntimeError):
    """The models folder, its manifest or one model folder is missing."""


@dataclass(frozen=True)
class ModelVersions:
    gemma: str
    marian: str
    marian_directions: dict[str, str]      # "en-es" -> model_version


def check_models_dir(models_dir: Path) -> ModelVersions:
    """Check the export layout and read the model versions from the manifest."""
    if not models_dir.is_dir():
        raise ModelsNotFoundError(f"Models folder not found: {models_dir.resolve()}. {EXPORT_HINT}")
    for name in [GEMMA_DIR, *(f"opus-mt-{pair}" for pair in MARIAN_PAIRS)]:
        if not (models_dir / name).is_dir():
            raise ModelsNotFoundError(f"Model folder not found: {(models_dir / name).resolve()}. "
                                      f"{EXPORT_HINT}")
    manifest_path = models_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ModelsNotFoundError(f"Model manifest not found: {manifest_path.resolve()}. "
                                  f"{EXPORT_HINT}")
    try:
        engines = json.loads(manifest_path.read_text(encoding="utf-8"))["engines"]
        directions = dict(engines["marian"]["directions"])
        versions = ModelVersions(engines["gemma"]["model_version"],
                                 engines["marian"]["model_version"], directions)
        missing = [pair for pair in MARIAN_PAIRS if pair not in directions]
    except (KeyError, TypeError, ValueError):
        missing = ["engines"]
    if missing:
        raise ModelsNotFoundError(f"Model manifest is incomplete: {manifest_path.resolve()}. "
                                  f"{EXPORT_HINT}")
    return versions


class LocalTranslationService:
    """TranslationService over two SegmentEngines; one lock around all inference."""

    def __init__(self, gemma: SegmentEngine, marian: SegmentEngine, versions: ModelVersions,
                 max_segment_tokens: int = MAX_SEGMENT_TOKENS) -> None:
        self._engines = {EngineId.GEMMA: gemma, EngineId.MARIAN: marian}
        self.versions = versions
        self.max_segment_tokens = max_segment_tokens
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> LocalTranslationService:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")    # effective only if the Hub is not imported yet
        models_dir = Path(os.environ.get(MODELS_DIR_ENV, DEFAULT_MODELS_DIR))
        versions = check_models_dir(models_dir)
        from offline_translator.app.engines import GemmaAdapter, MarianAdapter
        from offline_translator.engines import GemmaEngine, MarianEngine   # loads torch

        gemma = GemmaEngine(str(models_dir / GEMMA_DIR), device="cpu")      # fp32 on CPU, now
        marian = MarianEngine(device="cpu", model_dir=models_dir, keep_loaded=True)   # lazy
        log.info("models loaded from %s (gemma %s, marian %s)", models_dir.resolve(),
                 versions.gemma, versions.marian)
        return cls(GemmaAdapter(gemma), MarianAdapter(marian), versions)

    def engines(self) -> list[EngineInfo]:
        return [EngineInfo(EngineId.GEMMA, ENGINE_LABELS[EngineId.GEMMA], self.versions.gemma, True),
                EngineInfo(EngineId.MARIAN, ENGINE_LABELS[EngineId.MARIAN], self.versions.marian,
                           False)]

    def model_version(self, engine: EngineId, source: str, target: str) -> str:
        if engine is EngineId.MARIAN:
            return self.versions.marian_directions[f"{source}-{target}"]
        return self.versions.gemma

    def translate(self, text: str, source: str, target: str,
                  engine: str = EngineId.GEMMA) -> TranslationResult:
        start = time.perf_counter()
        clean = validate_request(text, source, target, engine)
        engine_id = EngineId(engine)
        failure: str | None = None
        stats: dict[str, int] = {}
        try:
            with self._lock:
                translation = self._translate(self._engines[engine_id], clean, source, target,
                                              stats)
        except TranslationError:
            raise
        except Exception as err:            # noqa: BLE001 - re-raised below without the original
            failure = type(err).__name__
        if failure is not None:             # outside `except`: no __context__ with the original
            log.error("translation failed: %s (engine=%s direction=%s-%s chars=%d)", failure,
                      engine_id, source, target, len(clean))
            raise InternalTranslationError()
        latency_ms = (time.perf_counter() - start) * 1000
        log.info("translated engine=%s direction=%s-%s chars=%d segments=%d retried=%d "
                 "latency_ms=%.0f", engine_id, source, target, len(clean),
                 stats.get("segments", 0), stats.get("retried", 0), latency_ms)
        return TranslationResult(translation, engine_id, self.model_version(engine_id, source, target),
                                 latency_ms)

    def count_segments(self, text: str, source: str, target: str,
                       engine: str = EngineId.GEMMA) -> int:
        """Segments this text is sent as (no translation; may load a Marian direction)."""
        clean = validate_request(text, source, target, engine)
        segment_engine = self._engines[EngineId(engine)]
        with self._lock:
            lines = segmenter.plan(clean, self.max_segment_tokens,
                                   lambda s: segment_engine.length(s, source, target))
        return sum(1 for s in segmenter.segments(lines) if segmenter.has_letters(s))

    def _translate(self, engine: SegmentEngine, text: str, src: str, tgt: str,
                   stats: dict[str, int]) -> str:
        def length(segment: str) -> int:
            return engine.length(segment, src, tgt)

        lines = segmenter.plan(text, self.max_segment_tokens, length)
        segments = segmenter.segments(lines)
        outputs = list(segments)                                  # no letters: kept as they are
        todo = [i for i, s in enumerate(segments) if segmenter.has_letters(s)]
        results = engine.translate_segments([segments[i] for i in todo], src, tgt) if todo else []
        stats["segments"] = len(todo)
        for i, result in zip(todo, results, strict=True):
            outputs[i] = result.text
            if result.hit_limit:
                stats["retried"] = stats.get("retried", 0) + 1
                outputs[i] = self._retry(engine, segments[i], src, tgt, length)
        return segmenter.join(lines, outputs)

    @staticmethod
    def _retry(engine: SegmentEngine, segment: str, src: str, tgt: str, length) -> str:  # noqa: ANN001
        """Split a cut-off segment at half its own length and translate once more, or fail."""
        pieces = segmenter.split_long(segment, max(1, length(segment) // 2), length)
        if len(pieces) < 2:
            raise TranslationError(ErrorCode.TEXT_TOO_LONG, LIMIT_MESSAGE)
        texts = [piece for piece, _ in pieces]
        todo = [i for i, t in enumerate(texts) if segmenter.has_letters(t)]
        outputs = list(texts)
        for i, result in zip(todo, engine.translate_segments([texts[i] for i in todo], src, tgt),
                             strict=True):
            if result.hit_limit:
                raise TranslationError(ErrorCode.TEXT_TOO_LONG, LIMIT_MESSAGE)
            outputs[i] = result.text
        return segmenter.join_pieces(pieces, outputs)
