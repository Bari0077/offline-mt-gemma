"""FastAPI app factory: API routes plus the Gradio UI mounted at "/".

Run: `uv run uvicorn --factory offline_translator.app.main:create_app --host 0.0.0.0 --port 7860`
`APP_FAKE_ENGINE=1` serves FakeTranslationService (no model).
"""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # before gradio is imported

import gradio as gr  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from offline_translator.app.contract import TranslationService  # noqa: E402
from offline_translator.app.fake import FakeTranslationService  # noqa: E402
from offline_translator.app.ui import UI_CSS, UI_THEME, build_ui  # noqa: E402

SERVICE_MODULE = "offline_translator.app.service"


def service_from_env() -> TranslationService:
    """APP_FAKE_ENGINE=1 selects the fake; otherwise LocalTranslationService.from_env()."""
    if os.environ.get("APP_FAKE_ENGINE") == "1":
        return FakeTranslationService()
    try:
        from offline_translator.app.service import LocalTranslationService   # lazy: loads torch
    except ModuleNotFoundError as err:
        if err.name != SERVICE_MODULE:
            raise
        raise RuntimeError(f"{SERVICE_MODULE} is not implemented yet; "
                           "set APP_FAKE_ENGINE=1 to use the fake service.") from err
    return LocalTranslationService.from_env()


def create_app(service: TranslationService | None = None) -> FastAPI:
    service = service if service is not None else service_from_env()
    # docs and redoc pages load JavaScript from a CDN, which does not work offline.
    app = FastAPI(title="Offline Translator", docs_url=None, redoc_url=None)
    app.state.service = service

    # Register ALL API routes (/health, the /v1 routes of stage A) BEFORE the Gradio mount below:
    # the mount at "/" catches every path that is not routed yet.
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return gr.mount_gradio_app(app, build_ui(service), path="/", theme=UI_THEME, css=UI_CSS)
