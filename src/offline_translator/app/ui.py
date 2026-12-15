"""Placeholder Gradio UI (owner: Vuslat replaces the body of build_ui; keep its signature).

Gradio 6: theme and css are passed to gr.mount_gradio_app in main.py, not to gr.Blocks.
"""
from __future__ import annotations

import gradio as gr

from offline_translator.app.contract import (LANGUAGES, MAX_INPUT_CHARS, TranslationError,
                                             TranslationService)

SYSTEM_FONTS = ["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto",
                "Helvetica Neue", "Arial", "sans-serif"]
SYSTEM_MONO_FONTS = ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"]

# System fonts only: the default theme would fetch Inter from Google Fonts, which breaks offline use.
UI_THEME = gr.themes.Default(font=SYSTEM_FONTS, font_mono=SYSTEM_MONO_FONTS)
UI_CSS = ".gradio-container { max-width: 960px !important; margin: 0 auto; }"


def build_ui(service: TranslationService) -> gr.Blocks:
    engines = service.engines()
    default_engine = next((e.id.value for e in engines if e.default), engines[0].id.value)
    languages = [(name, code) for code, name in LANGUAGES.items()]

    def translate(text: str, source: str, target: str, engine: str) -> str:
        try:
            return service.translate(text, source, target, engine).translation
        except TranslationError as err:
            raise gr.Error(err.message) from None

    with gr.Blocks(title="Offline Translator", analytics_enabled=False) as demo:
        gr.Markdown("# Offline Translator")
        with gr.Row():
            source = gr.Dropdown(languages, value="en", label="From")
            target = gr.Dropdown(languages, value="es", label="To")
            engine = gr.Radio([(e.label, e.id.value) for e in engines], value=default_engine,
                              label="Engine")
        text = gr.Textbox(label=f"Text (max. {MAX_INPUT_CHARS} characters)", lines=6)
        button = gr.Button("Translate", variant="primary")
        output = gr.Textbox(label="Translation", lines=6, interactive=False)
        button.click(translate, inputs=[text, source, target, engine], outputs=output)
    return demo
