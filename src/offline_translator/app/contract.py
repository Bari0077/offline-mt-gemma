"""The shared contract between the UI, the API and the translation engines.

Light module: no torch, no gradio, no model. Everything that translates goes through `validate_request`.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from offline_translator.common import DIRECTIONS, LANG_NAMES

MAX_INPUT_CHARS = 1500
SUPPORTED_DIRECTIONS: tuple[tuple[str, str], ...] = tuple(DIRECTIONS)
LANGUAGES: dict[str, str] = dict(LANG_NAMES)


class EngineId(StrEnum):
    GEMMA = "gemma"
    MARIAN = "marian"


class ErrorCode(StrEnum):
    EMPTY_TEXT = "empty_text"
    UNSUPPORTED_DIRECTION = "unsupported_direction"
    TEXT_TOO_LONG = "text_too_long"
    UNKNOWN_ENGINE = "unknown_engine"


class TranslationError(Exception):
    """A rejected request. `message` is a fixed template and never contains the user's text."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class EngineInfo:
    id: EngineId
    label: str
    model_version: str
    default: bool


@dataclass(frozen=True)
class TranslationResult:
    translation: str
    engine: EngineId
    model_version: str
    latency_ms: float


@runtime_checkable
class TranslationService(Protocol):
    def engines(self) -> list[EngineInfo]: ...

    def translate(self, text: str, source: str, target: str,
                  engine: str = EngineId.GEMMA) -> TranslationResult: ...


def _direction_list() -> str:
    return ", ".join(f"{s}→{t}" for s, t in SUPPORTED_DIRECTIONS)


def validate_request(text: str, source: str, target: str, engine: str) -> str:
    """Check one request and return the text that must be translated.

    Services must translate the RETURNED value (the input with leading and trailing whitespace
    stripped), not the raw input. The length limit `MAX_INPUT_CHARS` counts characters after
    stripping. Checks run in this order: engine, direction, empty text, length.
    Raises `TranslationError`; its message never contains the user's text.
    """
    if engine not in {e.value for e in EngineId}:
        raise TranslationError(ErrorCode.UNKNOWN_ENGINE,
                               f"Unknown engine. Available: {', '.join(e.value for e in EngineId)}.")
    if (source, target) not in SUPPORTED_DIRECTIONS:
        raise TranslationError(ErrorCode.UNSUPPORTED_DIRECTION,
                               f"Unsupported direction. Supported: {_direction_list()}.")
    stripped = text.strip()
    if not stripped:
        raise TranslationError(ErrorCode.EMPTY_TEXT, "Please enter some text to translate.")
    if len(stripped) > MAX_INPUT_CHARS:
        raise TranslationError(ErrorCode.TEXT_TOO_LONG,
                               f"Text is too long: {len(stripped)} characters, "
                               f"the limit is {MAX_INPUT_CHARS}.")
    return stripped
