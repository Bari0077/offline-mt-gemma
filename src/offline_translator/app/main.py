"""FastAPI app factory: API routes plus the Gradio UI mounted at "/".

Run: `uv run uvicorn --factory offline_translator.app.main:create_app --host 0.0.0.0 --port 7860`
`APP_FAKE_ENGINE=1` serves FakeTranslationService (no model); otherwise the real models are loaded
from MODELS_DIR (default ./models).
"""
from __future__ import annotations

import logging
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # before gradio is imported
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # read when huggingface_hub is imported: no Hub calls

import gradio as gr  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from offline_translator.app.api import register_api  # noqa: E402
from offline_translator.app.contract import TranslationService  # noqa: E402
from offline_translator.app.fake import FakeTranslationService  # noqa: E402
from offline_translator.app.ui import UI_CSS, UI_THEME, build_ui  # noqa: E402

APP_LOGGER = "offline_translator.app"


def service_from_env() -> TranslationService:
    """APP_FAKE_ENGINE=1 selects the fake; otherwise LocalTranslationService.from_env()."""
    if os.environ.get("APP_FAKE_ENGINE") == "1":
        return FakeTranslationService()
    from offline_translator.app.service import LocalTranslationService

    return LocalTranslationService.from_env()


def _configure_logging() -> None:
    """INFO lines of the app logger (counts only, never user text) next to uvicorn's."""
    logger = logging.getLogger(APP_LOGGER)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)


def create_app(service: TranslationService | None = None) -> FastAPI:
    _configure_logging()
    service = service if service is not None else service_from_env()
    # docs and redoc pages load JavaScript from a CDN, which does not work offline.
    app = FastAPI(title="Offline Translator", docs_url=None, redoc_url=None)
    app.state.service = service

    # Register ALL API routes BEFORE the Gradio mount below: the mount at "/" catches every path
    # that is not routed yet.
    @app.get("/health")
    async def health() -> dict[str, str]:      # async: runs on the event loop, never waits for
        return {"status": "ok"}                # the threadpool where inference runs

    register_api(app, service)
    # footer_links=[]: no footer (no API docs, "built with Gradio" or settings links).
    return gr.mount_gradio_app(app, build_ui(service), path="/", theme=UI_THEME, css=UI_CSS,
                               footer_links=[])
