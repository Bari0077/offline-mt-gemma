"""REST API: GET /v1/engines, POST /v1/translate. Errors are JSON {code, message}.

No response or log line repeats the user's text, including FastAPI's request validation errors:
their messages are rebuilt from field names and error types only.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from offline_translator.app.contract import (EngineId, ErrorCode, TranslationError,
                                             TranslationService)
from offline_translator.app.service import InternalTranslationError

log = logging.getLogger("offline_translator.app")

INVALID_REQUEST = "invalid_request"
REQUEST_FIELDS = ("text", "source", "target", "engine")
_CONTRACT_CODES = {c.value for c in ErrorCode}


class TranslateRequest(BaseModel):
    text: str
    source: str
    target: str
    engine: str = EngineId.GEMMA.value


class TranslateResponse(BaseModel):
    translation: str
    engine: str
    model_version: str
    latency_ms: float


class EngineResponse(BaseModel):
    id: str
    label: str
    model_version: str
    default: bool


class ErrorResponse(BaseModel):
    code: str
    message: str


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message})


def _safe_location(loc: tuple) -> str:
    """Field path from known names and indexes only (a location could otherwise hold input)."""
    parts = [p if p in REQUEST_FIELDS else str(p) if isinstance(p, int) else "?"
             for p in loc if p != "body"]
    return ".".join(parts) or "body"


def validation_message(exc: RequestValidationError) -> str:
    problems = [f"{'body' if e.get('type') == 'json_invalid' else _safe_location(tuple(e.get('loc', ())))}"
                f" ({e.get('type', 'invalid')})" for e in exc.errors()]   # json_invalid loc: offset
    return ("Invalid request body: " + ", ".join(problems) + ". Expected JSON "
            '{"text": str, "source": str, "target": str, "engine": "gemma" | "marian"}.')


async def _translation_error(request: Request, exc: TranslationError) -> JSONResponse:
    code = str(exc.code)
    return error_response(400 if code in _CONTRACT_CODES else 500, code, exc.message)


async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return error_response(422, INVALID_REQUEST, validation_message(exc))


def register_api(app: FastAPI, service: TranslationService) -> None:
    """Add the /v1 routes and their error handlers (call before mounting Gradio at "/")."""
    router = APIRouter(prefix="/v1")
    errors = {400: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
              500: {"model": ErrorResponse}}

    @router.get("/engines", response_model=list[EngineResponse])
    def engines() -> list[EngineResponse]:
        return [EngineResponse(id=e.id.value, label=e.label, model_version=e.model_version,
                               default=e.default) for e in service.engines()]

    # Plain `def`: FastAPI runs it in its threadpool, so inference never blocks the event loop.
    @router.post("/translate", response_model=TranslateResponse, responses=errors)
    def translate(body: TranslateRequest) -> TranslateResponse:
        failure: str | None = None
        try:
            result = service.translate(body.text, body.source, body.target, body.engine)
        except TranslationError:
            raise
        except Exception as err:            # noqa: BLE001 - re-raised below without the original
            failure = type(err).__name__
        if failure is not None:
            log.error("translate endpoint failed: %s", failure)
            raise InternalTranslationError()
        return TranslateResponse(translation=result.translation, engine=result.engine.value,
                                 model_version=result.model_version, latency_ms=result.latency_ms)

    app.include_router(router)
    app.add_exception_handler(TranslationError, _translation_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
