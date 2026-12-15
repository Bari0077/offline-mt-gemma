"""A model-free TranslationService for UI work, tests and Docker smoke checks (APP_FAKE_ENGINE=1)."""
from __future__ import annotations

import time

from offline_translator.app.contract import EngineId, EngineInfo, TranslationResult, validate_request

FAKE_MODEL_VERSION = "fake"


class FakeTranslationService:
    """Returns a tagged copy of the input; validates exactly like the real service."""

    def engines(self) -> list[EngineInfo]:
        return [
            EngineInfo(EngineId.GEMMA, "Gemma 3 270M + LoRA", FAKE_MODEL_VERSION, default=True),
            EngineInfo(EngineId.MARIAN, "OPUS-MT Marian", FAKE_MODEL_VERSION, default=False),
        ]

    def translate(self, text: str, source: str, target: str,
                  engine: str = EngineId.GEMMA) -> TranslationResult:
        start = time.perf_counter()
        clean = validate_request(text, source, target, engine)
        translation = f"[fake {engine} {source}→{target}] {clean}"
        latency_ms = (time.perf_counter() - start) * 1000
        return TranslationResult(translation, EngineId(engine), FAKE_MODEL_VERSION, latency_ms)
