"""M3 app contract, fake service and app factory. No model, no network."""
from __future__ import annotations

import dataclasses
import importlib
import importlib.util
from types import ModuleType

import pytest

from offline_translator.app.contract import (MAX_INPUT_CHARS, SUPPORTED_DIRECTIONS, EngineId,
                                             EngineInfo, ErrorCode, TranslationError,
                                             TranslationResult, TranslationService,
                                             validate_request)
from offline_translator.app.fake import FakeTranslationService
from offline_translator.common import DIRECTIONS

SECRET = "ZqX-private-sentence-7731"


def error_of(**kwargs: str) -> TranslationError:
    args = {"text": "Hello", "source": "en", "target": "es", "engine": "gemma"} | kwargs
    with pytest.raises(TranslationError) as info:
        validate_request(**args)
    return info.value


# --- contract -----------------------------------------------------------------------------------

def test_constants() -> None:
    assert MAX_INPUT_CHARS == 1500
    assert [e.value for e in EngineId] == ["gemma", "marian"]
    assert {c.value for c in ErrorCode} == {"empty_text", "unsupported_direction",
                                            "text_too_long", "unknown_engine"}
    assert list(SUPPORTED_DIRECTIONS) == DIRECTIONS


def test_valid_request_returns_stripped_text() -> None:
    assert validate_request("  Hello world \n", "en", "es", "gemma") == "Hello world"
    for src, tgt in DIRECTIONS:
        for engine in EngineId:
            assert validate_request("x", src, tgt, engine) == "x"


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_empty_text(text: str) -> None:
    assert error_of(text=text).code is ErrorCode.EMPTY_TEXT


@pytest.mark.parametrize(("source", "target"), [("en", "en"), ("es", "fr"), ("de", "en"), ("en", "")])
def test_unsupported_direction(source: str, target: str) -> None:
    assert error_of(source=source, target=target).code is ErrorCode.UNSUPPORTED_DIRECTION


def test_unknown_engine() -> None:
    assert error_of(engine="gpt").code is ErrorCode.UNKNOWN_ENGINE


def test_length_limit_counts_characters_after_stripping() -> None:
    assert validate_request(" " * 10 + "a" * MAX_INPUT_CHARS + " " * 10, "en", "es", "gemma")
    assert validate_request("é" * MAX_INPUT_CHARS, "en", "es", "gemma")      # characters, not bytes
    assert error_of(text="a" * (MAX_INPUT_CHARS + 1)).code is ErrorCode.TEXT_TOO_LONG


def test_check_order_engine_direction_empty_length() -> None:
    assert error_of(text="", source="xx", engine="gpt").code is ErrorCode.UNKNOWN_ENGINE
    assert error_of(text="", source="xx").code is ErrorCode.UNSUPPORTED_DIRECTION
    assert error_of(text="   ").code is ErrorCode.EMPTY_TEXT


@pytest.mark.parametrize("kwargs", [
    {"text": SECRET * 100},
    {"text": SECRET, "source": "de"},
    {"text": SECRET, "engine": "gpt"},
    {"text": SECRET, "engine": SECRET},
    {"text": SECRET, "source": SECRET},
])
def test_error_message_never_contains_user_text(kwargs: dict[str, str]) -> None:
    err = error_of(**kwargs)
    assert SECRET not in err.message and SECRET not in str(err)
    assert err.message


def test_dataclasses_are_frozen() -> None:
    info = EngineInfo(EngineId.GEMMA, "Gemma 3 270M + LoRA", "v1", True)
    result = TranslationResult("Hola", EngineId.GEMMA, "v1", 1.0)
    for obj in (info, result):
        with pytest.raises(dataclasses.FrozenInstanceError):
            obj.model_version = "v2"  # type: ignore[misc]


# --- fake service -------------------------------------------------------------------------------

def test_fake_satisfies_protocol() -> None:
    assert isinstance(FakeTranslationService(), TranslationService)


def test_fake_engines_have_one_default_gemma() -> None:
    engines = FakeTranslationService().engines()
    assert [e.id for e in engines] == [EngineId.GEMMA, EngineId.MARIAN]
    assert [e.id for e in engines if e.default] == [EngineId.GEMMA]


def test_fake_translates_stripped_text() -> None:
    result = FakeTranslationService().translate("  Hello  ", "en", "fr", engine="marian")
    assert result.translation.endswith(" Hello") and "  Hello" not in result.translation
    assert result.engine is EngineId.MARIAN and result.latency_ms >= 0
    assert FakeTranslationService().translate("Hi", "en", "es").engine is EngineId.GEMMA


def test_fake_uses_validate_request() -> None:
    with pytest.raises(TranslationError) as info:
        FakeTranslationService().translate(" ", "en", "es")
    assert info.value.code is ErrorCode.EMPTY_TEXT


# --- app factory --------------------------------------------------------------------------------

@pytest.fixture
def main() -> ModuleType:
    pytest.importorskip("gradio", reason="serve group not installed (uv sync)")
    pytest.importorskip("httpx", reason="serve group not installed (uv sync)")
    return importlib.import_module("offline_translator.app.main")


@pytest.fixture
def client(main: ModuleType):
    from fastapi.testclient import TestClient

    with TestClient(main.create_app(FakeTranslationService())) as test_client:
        yield test_client


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_cdn_docs_are_off(client) -> None:
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404


def test_ui_is_served_at_root(client) -> None:
    response = client.get("/")
    assert response.status_code == 200 and "text/html" in response.headers["content-type"]


def test_env_selects_fake(main: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_FAKE_ENGINE", "1")
    assert isinstance(main.service_from_env(), FakeTranslationService)


def test_missing_real_service_is_a_clear_error(main: ModuleType,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_FAKE_ENGINE", raising=False)
    if importlib.util.find_spec(main.SERVICE_MODULE) is not None:
        pytest.skip("app/service.py exists; covered by its own tests")
    with pytest.raises(RuntimeError, match="APP_FAKE_ENGINE=1"):
        main.service_from_env()
