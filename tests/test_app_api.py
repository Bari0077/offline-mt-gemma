"""REST API over HTTP with stub engines: routes, errors as {code, message}, no user text, /health."""
from __future__ import annotations

import logging
import threading

import pytest

pytest.importorskip("gradio", reason="serve group not installed (uv sync)")
pytest.importorskip("httpx", reason="serve group not installed (uv sync)")

from fastapi.testclient import TestClient  # noqa: E402

from offline_translator.app.contract import MAX_INPUT_CHARS, SUPPORTED_DIRECTIONS  # noqa: E402
from offline_translator.app.fake import FakeTranslationService  # noqa: E402
from offline_translator.app.main import create_app  # noqa: E402
from offline_translator.app.service import (INTERNAL_MESSAGE, LIMIT_MESSAGE,  # noqa: E402
                                            LocalTranslationService)
from test_app_service import VERSIONS, StubEngine  # noqa: E402

SECRET = "ZqX-private-sentence-7731"
RESPONSE_FIELDS = {"translation", "engine", "model_version", "latency_ms"}


def make_client(gemma: StubEngine | None = None, marian: StubEngine | None = None) -> TestClient:
    service = LocalTranslationService(gemma or StubEngine("g"), marian or StubEngine("m"), VERSIONS)
    return TestClient(create_app(service))


@pytest.fixture
def client():
    with make_client() as test_client:
        yield test_client


def body(text: str = "Hello world.", source: str = "en", target: str = "es", **extra) -> dict:
    return {"text": text, "source": source, "target": target, **extra}


# --- routes -------------------------------------------------------------------------------------

def test_engines(client: TestClient) -> None:
    response = client.get("/v1/engines")
    assert response.status_code == 200
    assert response.json() == [
        {"id": "gemma", "label": "Gemma 3 270M + LoRA", "model_version": "gemma-v1", "default": True},
        {"id": "marian", "label": "OPUS-MT Marian", "model_version": "marian-v1", "default": False}]


@pytest.mark.parametrize("engine", ["gemma", "marian"])
@pytest.mark.parametrize(("src", "tgt"), SUPPORTED_DIRECTIONS)
def test_translate_all_directions_both_engines(client: TestClient, engine: str, src: str,
                                               tgt: str) -> None:
    response = client.post("/v1/translate", json=body(source=src, target=tgt, engine=engine))
    assert response.status_code == 200
    data = response.json()
    assert set(data) == RESPONSE_FIELDS
    tag = "g" if engine == "gemma" else "m"
    assert data["translation"] == f"<{tag} {src}-{tgt}: Hello world.>"
    assert data["engine"] == engine and data["latency_ms"] >= 0
    assert data["model_version"] == ("gemma-v1" if engine == "gemma" else f"opus-mt-{src}-{tgt}-v1")


def test_engine_defaults_to_gemma(client: TestClient) -> None:
    assert client.post("/v1/translate", json=body()).json()["engine"] == "gemma"


def test_sentences_and_line_breaks_over_http(client: TestClient) -> None:
    text = "First line. Second sentence!\n\n- A list item."
    data = client.post("/v1/translate", json=body(text, "en", "fr")).json()
    assert data["translation"] == ("<g en-fr: First line.> <g en-fr: Second sentence!>\n\n"
                                   "- <g en-fr: A list item.>")


def test_fake_service_through_api() -> None:
    with TestClient(create_app(FakeTranslationService())) as client:
        data = client.post("/v1/translate", json=body(engine="marian")).json()
    assert data["model_version"] == "fake" and set(data) == RESPONSE_FIELDS


def test_ui_health_and_footer(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert "text/html" in client.get("/").headers["content-type"]
    assert client.get("/config").json()["footer_links"] == []


# --- errors -------------------------------------------------------------------------------------

ERROR_CASES = {
    "empty_text": (body("   "), 400, "empty_text"),
    "too_long": (body(SECRET * (MAX_INPUT_CHARS // len(SECRET) + 1)), 400, "text_too_long"),
    "direction": (body(SECRET, source="de"), 400, "unsupported_direction"),
    "direction_secret": (body("Hi", source=SECRET), 400, "unsupported_direction"),
    "engine": (body(SECRET, engine=SECRET), 400, "unknown_engine"),
    "missing_field": ({"text": SECRET, "source": "en"}, 422, "invalid_request"),
    "wrong_type": ({"text": 123, "source": "en", "target": "es"}, 422, "invalid_request"),
    "list_text": (body([SECRET]), 422, "invalid_request"),
    "engine_type": (body(SECRET, engine={"x": SECRET}), 422, "invalid_request"),
    "list_body": ([SECRET], 422, "invalid_request"),
}


@pytest.mark.parametrize("payload, status, code", ERROR_CASES.values(), ids=ERROR_CASES.keys())
def test_errors_are_json_without_user_text(client: TestClient, caplog: pytest.LogCaptureFixture,
                                           capsys, payload, status: int, code: str) -> None:
    caplog.set_level(logging.DEBUG)
    response = client.post("/v1/translate", json=payload)
    assert response.status_code == status
    assert set(response.json()) == {"code", "message"} and response.json()["code"] == code
    out = capsys.readouterr()
    assert SECRET not in response.text + caplog.text + out.out + out.err


@pytest.mark.parametrize("raw, content_type", [
    ('{"text": "' + SECRET, "application/json"),                       # malformed JSON
    ('{"text": "' + SECRET + '", "source": "en", "target": "es"', "application/json"),
    (SECRET, "text/plain"),
    ("text=" + SECRET, "application/x-www-form-urlencoded"),
])
def test_malformed_bodies(client: TestClient, caplog: pytest.LogCaptureFixture, capsys, raw: str,
                          content_type: str) -> None:
    caplog.set_level(logging.DEBUG)
    response = client.post("/v1/translate", content=raw, headers={"content-type": content_type})
    assert response.status_code == 422 and response.json()["code"] == "invalid_request"
    assert "Invalid request body" in response.json()["message"]
    out = capsys.readouterr()
    assert SECRET not in response.text + caplog.text + out.out + out.err


def test_validation_message_names_fields_not_values(client: TestClient) -> None:
    message = client.post("/v1/translate", json={"text": 5, "target": "es"}).json()["message"]
    assert "text (string_type)" in message and "source (missing)" in message
    malformed = client.post("/v1/translate", content='{"text": "x',
                            headers={"content-type": "application/json"}).json()["message"]
    assert malformed.startswith("Invalid request body: body (json_invalid).")


def test_token_limit_is_text_too_long(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    with make_client(StubEngine("g", limit=lambda t: True)) as client:
        response = client.post("/v1/translate", json=body(f"{SECRET} and more words here."))
    assert response.status_code == 400
    assert response.json() == {"code": "text_too_long", "message": LIMIT_MESSAGE}
    assert SECRET not in response.text + caplog.text


def test_engine_failure_is_internal_error(caplog: pytest.LogCaptureFixture, capsys) -> None:
    caplog.set_level(logging.DEBUG)
    with make_client(marian=StubEngine("m", error=ValueError(f"bad input {SECRET}"))) as client:
        response = client.post("/v1/translate", json=body(SECRET, engine="marian"))
    assert response.status_code == 500
    assert response.json() == {"code": "internal_error", "message": INTERNAL_MESSAGE}
    out = capsys.readouterr()
    assert SECRET not in response.text + caplog.text + out.out + out.err


class BrokenService(FakeTranslationService):
    def translate(self, text: str, source: str, target: str, engine: str = "gemma"):
        raise KeyError(text)


def test_unexpected_service_exception_is_internal_error(caplog: pytest.LogCaptureFixture,
                                                        capsys) -> None:
    caplog.set_level(logging.DEBUG)
    with TestClient(create_app(BrokenService())) as client:
        response = client.post("/v1/translate", json=body(SECRET))
    assert response.status_code == 500 and response.json()["code"] == "internal_error"
    out = capsys.readouterr()
    assert SECRET not in response.text + caplog.text + out.out + out.err


# --- /health while inference runs ---------------------------------------------------------------

class BlockingEngine(StubEngine):
    def __init__(self) -> None:
        super().__init__("g")
        self.entered, self.release = threading.Event(), threading.Event()

    def translate_segments(self, texts, src, tgt):
        self.entered.set()
        assert self.release.wait(10)
        return super().translate_segments(texts, src, tgt)


def test_health_answers_while_translation_is_running() -> None:
    engine = BlockingEngine()
    with make_client(engine) as client:
        responses: list = []
        workers = [threading.Thread(target=lambda: responses.append(
            client.post("/v1/translate", json=body()))) for _ in range(3)]   # 1 running, 2 waiting
        for worker in workers:
            worker.start()
        try:
            assert engine.entered.wait(10)
            health = client.get("/health")
            assert health.status_code == 200 and health.json() == {"status": "ok"}
            assert not engine.release.is_set() and len(responses) == 0
        finally:
            engine.release.set()
            for worker in workers:
                worker.join(10)
    assert [r.status_code for r in responses] == [200, 200, 200]
