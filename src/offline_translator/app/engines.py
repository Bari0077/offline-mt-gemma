"""App-side adapters around GemmaEngine / MarianEngine: token length and checked translation.

No torch import at module level; the engines are created by LocalTranslationService.from_env().
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from offline_translator.engines import GemmaEngine, Generated, MarianEngine

BATCH_SIZE = 16          # the engines' default batch size


class SegmentEngine(Protocol):
    def length(self, text: str, src: str, tgt: str) -> int: ...

    def translate_segments(self, texts: list[str], src: str, tgt: str) -> list[Generated]: ...


def _token_count(tokenizer, text: str) -> int:   # noqa: ANN001
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


class GemmaAdapter:
    def __init__(self, engine: GemmaEngine) -> None:
        self.engine = engine

    def length(self, text: str, src: str, tgt: str) -> int:
        return _token_count(self.engine.tokenizer, text)

    def translate_segments(self, texts: list[str], src: str, tgt: str) -> list[Generated]:
        return self.engine.translate_checked(texts, src, tgt, batch_size=BATCH_SIZE)


class MarianAdapter:
    def __init__(self, engine: MarianEngine) -> None:
        self.engine = engine

    def length(self, text: str, src: str, tgt: str) -> int:
        return _token_count(self.engine.tokenizer_for(src, tgt), text)

    def translate_segments(self, texts: list[str], src: str, tgt: str) -> list[Generated]:
        return self.engine.translate_checked(texts, src, tgt, batch_size=BATCH_SIZE)
