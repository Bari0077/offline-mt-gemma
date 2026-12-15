"""LocalTranslationService with stub engines: directions, segments, limit retry, errors, no user text."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from offline_translator.app import service as service_module
from offline_translator.app.contract import (MAX_INPUT_CHARS, SUPPORTED_DIRECTIONS, EngineId,
                                             ErrorCode, TranslationError, TranslationService)
from offline_translator.app.engines import GemmaAdapter, MarianAdapter
from offline_translator.app.service import (INTERNAL_MESSAGE, LIMIT_MESSAGE,
                                            InternalTranslationError, LocalTranslationService,
                                            ModelsNotFoundError, ModelVersions, check_models_dir)
from offline_translator.engines import Generated
from offline_translator.model_export import GEMMA_DIR, MARIAN_PAIRS

SECRET = "ZqX-private-sentence-7731"
VERSIONS = ModelVersions("gemma-v1", "marian-v1", {p: f"opus-mt-{p}-v1" for p in MARIAN_PAIRS})


class StubEngine:
    """Tags each segment; length in words. `limit(text)` says which outputs hit the token limit."""

    def __init__(self, name: str, limit=lambda text: False, error: Exception | None = None,
                 delay: float = 0.0) -> None:
        self.name, self.limit, self.error, self.delay = name, limit, error, delay
        self.calls: list[list[str]] = []
        self.active = 0
        self.max_active = 0
        self._count = threading.Lock()

    def length(self, text: str, src: str, tgt: str) -> int:
        return len(text.split())

    def translate_segments(self, texts: list[str], src: str, tgt: str) -> list[Generated]:
        with self._count:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.error:
                raise self.error
            time.sleep(self.delay)
            self.calls.append(list(texts))
            return [Generated(f"<{self.name} {src}-{tgt}: {t}>", self.limit(t)) for t in texts]
        finally:
            with self._count:
                self.active -= 1


def make(gemma: StubEngine | None = None, marian: StubEngine | None = None,
         max_segment_tokens: int = 128) -> LocalTranslationService:
    return LocalTranslationService(gemma or StubEngine("g"), marian or StubEngine("m"), VERSIONS,
                                   max_segment_tokens)


# --- protocol, engines, directions --------------------------------------------------------------

def test_satisfies_protocol() -> None:
    assert isinstance(make(), TranslationService)


def test_engines_list() -> None:
    engines = make().engines()
    assert [(e.id, e.label, e.model_version, e.default) for e in engines] == [
        (EngineId.GEMMA, "Gemma 3 270M + LoRA", "gemma-v1", True),
        (EngineId.MARIAN, "OPUS-MT Marian", "marian-v1", False)]


@pytest.mark.parametrize("engine", ["gemma", "marian"])
@pytest.mark.parametrize(("src", "tgt"), SUPPORTED_DIRECTIONS)
def test_all_directions_both_engines(engine: str, src: str, tgt: str) -> None:
    result = make().translate("  Hello world.  ", src, tgt, engine)
    tag = "g" if engine == "gemma" else "m"
    assert result.translation == f"<{tag} {src}-{tgt}: Hello world.>"
    assert result.engine is EngineId(engine) and result.latency_ms >= 0
    assert result.model_version == ("gemma-v1" if engine == "gemma" else f"opus-mt-{src}-{tgt}-v1")


def test_default_engine_is_gemma() -> None:
    assert make().translate("Hi.", "en", "es").engine is EngineId.GEMMA


# --- segments -----------------------------------------------------------------------------------

def test_sentences_and_lines_in_one_engine_call() -> None:
    gemma = StubEngine("g")
    text = "1. First sentence. Second one!\n\n---\n- Third ¿sí?"
    result = make(gemma).translate(text, "en", "es")
    assert gemma.calls == [["First sentence.", "Second one!", "Third ¿sí?"]]
    assert result.translation == ("1. <g en-es: First sentence.> <g en-es: Second one!>\n\n---\n"
                                  "- <g en-es: Third ¿sí?>")


def test_segments_are_normalized_before_translation() -> None:
    gemma = StubEngine("g")
    make(gemma).translate("Café   au lait.", "fr", "en")
    assert gemma.calls == [["Café au lait."]]


def test_text_without_letters_is_not_sent() -> None:
    gemma = StubEngine("g")
    assert make(gemma).translate("2026 --- 42", "en", "es").translation == "2026 --- 42"
    assert gemma.calls == []


def test_validate_request_is_used() -> None:
    for kwargs, code in [({"text": " "}, ErrorCode.EMPTY_TEXT),
                         ({"text": "a" * (MAX_INPUT_CHARS + 1)}, ErrorCode.TEXT_TOO_LONG),
                         ({"source": "de"}, ErrorCode.UNSUPPORTED_DIRECTION),
                         ({"engine": "gpt"}, ErrorCode.UNKNOWN_ENGINE)]:
        args = {"text": "Hi.", "source": "en", "target": "es", "engine": "gemma"} | kwargs
        with pytest.raises(TranslationError) as info:
            make().translate(**args)
        assert info.value.code is code


# --- token limit --------------------------------------------------------------------------------

def test_cut_off_segment_is_split_at_half_its_length_and_retried() -> None:
    long_sentence = "One two three four, five six seven eight."
    gemma = StubEngine("g", limit=lambda t: t == long_sentence)
    result = make(gemma).translate(f"Short. {long_sentence}", "en", "es")
    assert gemma.calls[0] == ["Short.", long_sentence]
    assert gemma.calls[1] == ["One two three four,", "five six seven eight."]     # 8 words -> 4
    assert result.translation == ("<g en-es: Short.> <g en-es: One two three four,> "
                                  "<g en-es: five six seven eight.>")


def test_repeating_short_sentence_is_split_by_its_own_length() -> None:
    sentence = "Hi, hi, hi, hi."
    gemma = StubEngine("g", limit=lambda t: t == sentence)
    make(gemma, max_segment_tokens=128).translate(sentence, "en", "es")
    assert gemma.calls[1] == ["Hi, hi,", "hi, hi."]


def test_still_cut_off_after_retry_is_text_too_long() -> None:
    gemma = StubEngine("g", limit=lambda t: True)
    with pytest.raises(TranslationError) as info:
        make(gemma).translate("one two three four five six.", "en", "es")
    assert info.value.code is ErrorCode.TEXT_TOO_LONG and info.value.message == LIMIT_MESSAGE
    assert len(gemma.calls) == 2


def test_unsplittable_piece_is_not_retried() -> None:
    gemma = StubEngine("g", limit=lambda t: True)
    with pytest.raises(TranslationError) as info:
        make(gemma).translate("Supercalifragilistic", "en", "es")
    assert info.value.code is ErrorCode.TEXT_TOO_LONG
    assert gemma.calls == [["Supercalifragilistic"]]


# --- failures and privacy -----------------------------------------------------------------------

def test_engine_exception_becomes_internal_error_without_user_text(
        caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    gemma = StubEngine("g", error=RuntimeError(f"tokenizer choked on {SECRET}"))
    with pytest.raises(InternalTranslationError) as info:
        make(gemma).translate(f"{SECRET}.", "en", "es")
    err = info.value
    assert isinstance(err, TranslationError) and str(err.code) == "internal_error"
    assert err.message == INTERNAL_MESSAGE and SECRET not in str(err)
    assert err.__cause__ is None and err.__context__ is None
    assert "RuntimeError" in caplog.text and SECRET not in caplog.text


def test_logs_never_contain_user_text(caplog: pytest.LogCaptureFixture, capsys) -> None:
    caplog.set_level(logging.DEBUG)
    svc = make(StubEngine("g", limit=lambda t: t.count(SECRET) == 2))         # retried once
    svc.translate(f"Hello {SECRET}, again {SECRET}.", "en", "es")
    with pytest.raises(TranslationError):
        make(StubEngine("g", limit=lambda t: True)).translate(f"{SECRET} {SECRET}.", "en", "es")
    with pytest.raises(TranslationError):
        svc.translate(SECRET, "en", "de")
    out = capsys.readouterr()
    assert "translated engine=gemma" in caplog.text
    assert SECRET not in caplog.text + out.out + out.err


def test_one_lock_around_inference() -> None:
    svc = make()
    shared = StubEngine("shared", delay=0.05)
    svc._engines = {EngineId.GEMMA: shared, EngineId.MARIAN: shared}
    threads = [threading.Thread(target=svc.translate, args=("Hi.", "en", "es", e))
               for e in ["gemma", "marian"] * 3]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(shared.calls) == 6 and shared.max_active == 1


# --- adapters -----------------------------------------------------------------------------------

class CountingTokenizer:
    def __call__(self, text: str, add_special_tokens: bool) -> dict:
        assert add_special_tokens is False
        return {"input_ids": text.split()}


def test_adapters_count_tokens_and_call_translate_checked() -> None:
    calls = []
    gemma = SimpleNamespace(tokenizer=CountingTokenizer(),
                            translate_checked=lambda t, s, g, batch_size: calls.append(
                                ("g", t, s, g, batch_size)) or [])
    marian = SimpleNamespace(tokenizer_for=lambda s, g: CountingTokenizer(),
                             translate_checked=lambda t, s, g, batch_size: calls.append(
                                 ("m", t, s, g, batch_size)) or [])
    assert GemmaAdapter(gemma).length("a b c", "en", "es") == 3
    assert MarianAdapter(marian).length("a b", "es", "en") == 2
    GemmaAdapter(gemma).translate_segments(["x"], "en", "fr")
    MarianAdapter(marian).translate_segments(["y"], "fr", "en")
    assert calls == [("g", ["x"], "en", "fr", 16), ("m", ["y"], "fr", "en", 16)]


# --- from_env and the models folder -------------------------------------------------------------

def fake_models(root: Path, manifest: dict | None = None) -> Path:
    for name in [GEMMA_DIR, *(f"opus-mt-{p}" for p in MARIAN_PAIRS)]:
        (root / name).mkdir(parents=True)
    engines = {"gemma": {"model_version": "gemma-v9"},
               "marian": {"model_version": "marian-v9",
                          "directions": {p: f"opus-mt-{p}-v9" for p in MARIAN_PAIRS}}}
    (root / "manifest.json").write_text(json.dumps(manifest or {"engines": engines}))
    return root


def test_missing_models_folder(tmp_path: Path) -> None:
    with pytest.raises(ModelsNotFoundError, match="Models folder not found: .*nothing"):
        check_models_dir(tmp_path / "nothing")


@pytest.mark.parametrize("name", [GEMMA_DIR, "opus-mt-fr-en"])
def test_missing_model_folder_is_named(tmp_path: Path, name: str) -> None:
    models = fake_models(tmp_path / "models")
    (models / name).rmdir()
    with pytest.raises(ModelsNotFoundError, match=f"Model folder not found: .*{name}"):
        check_models_dir(models)


def test_missing_or_incomplete_manifest(tmp_path: Path) -> None:
    models = fake_models(tmp_path / "models", manifest={"engines": {"gemma": {}}})
    with pytest.raises(ModelsNotFoundError, match="manifest is incomplete"):
        check_models_dir(models)
    (models / "manifest.json").unlink()
    with pytest.raises(ModelsNotFoundError, match="manifest not found"):
        check_models_dir(models)


def test_from_env_loads_gemma_on_cpu_and_marian_lazily(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    import offline_translator.engines as engines

    models = fake_models(tmp_path / "models")
    created: dict[str, tuple] = {}

    class FakeGemma:
        def __init__(self, path: str, device: str) -> None:
            created["gemma"] = (path, device)

    class FakeMarian:
        def __init__(self, device: str, model_dir: Path, keep_loaded: bool) -> None:
            created["marian"] = (device, model_dir, keep_loaded)

    monkeypatch.setattr(engines, "GemmaEngine", FakeGemma)
    monkeypatch.setattr(engines, "MarianEngine", FakeMarian)
    monkeypatch.setenv("MODELS_DIR", str(models))
    svc = LocalTranslationService.from_env()
    assert created == {"gemma": (str(models / GEMMA_DIR), "cpu"),
                       "marian": ("cpu", models, True)}
    assert svc.versions == ModelVersions("gemma-v9", "marian-v9",
                                         {p: f"opus-mt-{p}-v9" for p in MARIAN_PAIRS})
    assert [e.model_version for e in svc.engines()] == ["gemma-v9", "marian-v9"]


def test_default_models_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MODELS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ModelsNotFoundError, match=re.escape(str(tmp_path / service_module.DEFAULT_MODELS_DIR))):
        LocalTranslationService.from_env()
