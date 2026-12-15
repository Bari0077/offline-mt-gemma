"""Gradio UI of the offline translator (owner: Vuslat). `build_ui(service)` keeps its signature.

The UI talks only to the TranslationService it is given, so it behaves the same with the fake
and the real service. The logic lives in small Gradio-free functions that tests call directly.
Privacy: the user's text is never logged, saved or flagged; error messages never contain it.
Offline: system fonts, inline CSS and an inline SVG icon; nothing is loaded from the internet.
Gradio 6: theme and css are passed to gr.mount_gradio_app in main.py, not to gr.Blocks.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import gradio as gr

from offline_translator.app.contract import (LANGUAGES, MAX_INPUT_CHARS, SUPPORTED_DIRECTIONS,
                                             EngineInfo, TranslationError, TranslationResult,
                                             TranslationService)
from offline_translator.app.examples import EXAMPLES, Example

logger = logging.getLogger(__name__)

# System UI fonts (Segoe UI on Windows, SF Pro on macOS, Ubuntu/Roboto on Linux). The browser
# renders them, so they are the same inside or outside Docker and need no download.
SYSTEM_FONTS = ["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto",
                "Helvetica Neue", "Arial", "sans-serif"]
SYSTEM_MONO_FONTS = ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"]

# Near-neutral greys (zinc), one blue accent (Translate and focus only), two surface shades.
# Muted text: zinc-500 on light (4.8:1 on white), zinc-400 on dark (7:1 on zinc-900): WCAG AA.
UI_THEME = gr.themes.Default(
    primary_hue="blue", neutral_hue="zinc",
    text_size=gr.themes.sizes.text_md, spacing_size=gr.themes.sizes.spacing_md,
    radius_size=gr.themes.sizes.radius_md,
    font=SYSTEM_FONTS, font_mono=SYSTEM_MONO_FONTS,
).set(
    body_background_fill="*neutral_50", body_background_fill_dark="*neutral_950",
    block_background_fill="white", block_background_fill_dark="*neutral_900",
    body_text_color_subdued="*neutral_500", body_text_color_subdued_dark="*neutral_400",
    input_placeholder_color="*neutral_500", input_placeholder_color_dark="*neutral_400",
    checkbox_border_color="*neutral_500", checkbox_border_color_dark="*neutral_400",
    # Segmented engine control: the selected segment is the lighter one, the other is
    # transparent with grey text (the only radio on the page).
    checkbox_label_background_fill="transparent", checkbox_label_background_fill_dark="transparent",
    checkbox_label_background_fill_hover="*neutral_200",
    checkbox_label_background_fill_hover_dark="*neutral_800",
    checkbox_label_background_fill_selected="white",
    checkbox_label_background_fill_selected_dark="*neutral_600",
    checkbox_label_text_color="*neutral_500", checkbox_label_text_color_dark="*neutral_400",
    checkbox_label_text_color_selected="*neutral_900",
    checkbox_label_text_color_selected_dark="white",
    checkbox_label_border_color="transparent", checkbox_label_border_color_dark="transparent",
    checkbox_label_shadow="none",
)

# Spacing in multiples of 8 px; radius 8 px for controls, 16 px for the panel.
# Styled boxes use elem_id (one element), not elem_classes, so no style is applied twice.
UI_CSS = """
:root { --ot-surface-1: #ffffff; --ot-surface-2: #f4f4f5; --ot-amber: #b45309; --ot-line: #e4e4e7;
        --ot-muted: #71717a; }
.dark { --ot-surface-1: #18181b; --ot-surface-2: #222226; --ot-amber: #f59e0b; --ot-line: #3f3f46;
        --ot-muted: #a1a1aa; }
/* Fixed maximum width: the content can never resize the page. 1280 px gives each side about
   600 px, roughly 60-70 characters per line at 19 px: wider lines are harder to read. */
.gradio-container { width: 100% !important; max-width: 1280px !important; margin: 0 auto; }
footer { display: none !important; }
.ot-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0);
         white-space: nowrap; }

/* header */
/* Vertical rhythm: Gradio puts 16 px (layout_gap) between blocks; margins below add to it.
   title → selector 20 px, selector → panel 28 px, panel → examples 36 px. */
#header-row { align-items: flex-start; gap: 16px; flex-wrap: nowrap; margin-bottom: 12px; }
#header-left { gap: 20px !important; }
#app-title h1 { margin: 0; font-size: 34px; line-height: 1.15; font-weight: 650;
                letter-spacing: -0.02em; }
/* The 34 px title is taller than Gradio's text-block defaults, which then scroll: no fixed or
   maximum height and no scrolling anywhere in the header. */
#header-row, #header-left, #app-title, #app-title * {
    overflow: visible !important; max-height: none !important; height: auto !important; }
#offline-badge, #offline-badge .html-container { display: flex; justify-content: flex-end;
                                                 padding: 0 !important; margin: 0 !important; }
.ot-badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px;
            border: 1px solid var(--ot-line); border-radius: 999px; font-size: 13px;
            color: var(--ot-muted); }
#engine-row { align-items: center; gap: 16px; flex-wrap: nowrap; }
#engine-seg { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
#engine-seg .wrap { display: inline-flex; gap: 2px; padding: 2px; border: 1px solid var(--ot-line);
                    border-radius: 8px; background: var(--ot-surface-2); }
#engine-seg label { height: 28px; padding: 0 12px !important; margin: 0 !important;
                    border-radius: 6px; font-size: 14px; cursor: pointer;
                    justify-content: center; gap: 0 !important; }
/* Gradio indents the text after the (hidden) radio circle by 8 px: remove it to centre. */
#engine-seg label > * { margin-left: 0 !important; }
#engine-seg input[type=radio] { position: absolute; opacity: 0; width: 1px; height: 1px; }
#engine-seg label:has(input:focus-visible) { outline: 2px solid var(--color-accent); }

/* main panel: one rounded surface; the divider line and the colour change meet in the middle */
#panel { gap: 0 !important; flex-wrap: nowrap !important; border: 1px solid var(--ot-line);
         border-radius: 16px; background: var(--ot-surface-1); overflow: hidden; }
#src-col, #tgt-col { flex: 1 1 0 !important; min-width: 0 !important; padding: 16px !important;
                     gap: 8px !important; justify-content: space-between; }
#src-col { background: var(--ot-surface-1); }
#tgt-col { background: var(--ot-surface-2); }
#src-col:focus-within { box-shadow: inset 0 0 0 2px var(--color-accent); }
#panel .block, #panel .form { border: none !important; box-shadow: none !important;
                              background: transparent !important; padding: 0 !important; }
#panel textarea { font-size: 19px !important; line-height: 1.5 !important; border: none !important;
                  box-shadow: none !important; background: transparent !important;
                  padding: 8px 0 !important; overflow-wrap: anywhere; }
/* language dropdowns: no box, only as wide as the name, left edge flush with the text below,
   the arrow right after the name ("English ▾"). Gradio centres a narrower block, hence margin 0. */
#src-lang, #tgt-lang { width: auto !important; min-width: 0 !important; max-width: none !important;
                       flex: 0 0 auto !important; align-self: center !important;
                       margin: 0 !important; }
#src-lang .wrap, #tgt-lang .wrap { border: none !important; box-shadow: none !important;
                                   background: transparent !important; padding: 0 !important; }
#src-lang .wrap-inner, #tgt-lang .wrap-inner { padding: 0 !important; flex-wrap: nowrap !important; }
#src-lang .secondary-wrap, #tgt-lang .secondary-wrap { flex: 0 0 auto !important; min-width: 0 !important; }
#src-lang input, #tgt-lang input { width: 7.5ch !important; margin: 0 !important; padding: 0 !important;
                                   font-weight: 600; cursor: pointer; }
@supports (field-sizing: content) {
  #src-lang input, #tgt-lang input { width: auto !important; field-sizing: content; }
}
#src-lang .icon-wrap, #tgt-lang .icon-wrap { position: static !important; transform: none !important;
                                             margin-left: 4px; width: 16px; flex: 0 0 16px; }
/* Both top bars: same 48 px height, content vertically centred, so both texts start at the same
   height. The swap column's 20 px top padding centres the 40 px circle in that 48 px bar. */
#src-top, #tgt-top { height: 48px !important; min-height: 48px !important; max-height: 48px !important;
                     margin: 0 !important; padding: 0 !important; gap: 8px !important;
                     align-items: center !important; flex-wrap: nowrap !important; }
#tgt-top { justify-content: space-between; }
#copy-btn { align-self: center !important; margin: 0 !important; }
#swap-col { flex: 0 0 56px !important; min-width: 56px !important; max-width: 56px !important;
            padding: 20px 0 16px !important; align-items: center; justify-content: flex-start !important;
            background:
              linear-gradient(var(--ot-line), var(--ot-line)) center / 1px 100% no-repeat,
              linear-gradient(to right, var(--ot-surface-1) 50%, var(--ot-surface-2) 50%); }
#swap-btn { flex: 0 0 40px !important; width: 40px !important; height: 40px !important;
            min-width: 40px !important; max-width: 40px !important; padding: 0 !important;
            border-radius: 50% !important; border: 1px solid var(--ot-line) !important;
            background: var(--ot-surface-1) !important; font-size: 18px; line-height: 1;
            align-self: center; }

/* actions and messages */
.ot-quiet { background: none !important; border: none !important; box-shadow: none !important;
            color: var(--ot-muted) !important; font-size: 14px; padding: 4px 8px !important;
            flex: 0 0 auto !important; min-width: 0 !important; }
.ot-quiet:hover:not(:disabled) { color: var(--body-text-color) !important; }
.ot-quiet:disabled { opacity: 0.45; cursor: not-allowed; }
/* Bottom row of the input side, one flex row at the bottom of the panel:
   Clear (flush left with the input text) ... counter, 16 px, Translate (flush right). */
#src-bar { align-items: center !important; flex-wrap: nowrap !important; gap: 16px !important;
           margin: 0 !important; padding: 0 !important; min-height: 40px; }
#clear-btn { padding-left: 0 !important; margin: 0 auto 0 0 !important; }  /* pushes the rest right */
/* Gradio gives every block width: 100%; without width: auto the counter fills the row and
   pushes Translate out of the panel. */
#counter { flex: 0 1 auto !important; width: auto !important; min-width: 0 !important;
           margin: 0 !important; text-align: right; }
#translate-btn { flex: 0 0 auto !important; min-width: 128px; height: 40px; font-size: 15px;
                 margin: 0 !important; }
#counter, #counter * { font-size: 13px; color: var(--ot-muted) !important; }
#counter em { color: var(--ot-amber) !important; font-style: normal; font-weight: 600; }
#counter strong { color: var(--error-text-color) !important; }
#draft-notice { width: 100%; }
#draft-notice, #draft-notice * { font-size: 13px; color: var(--ot-amber) !important; white-space: nowrap; }
#meta, #meta * { font-size: 13px; color: var(--ot-muted) !important; }
#meta em { color: var(--ot-amber) !important; font-style: normal; }
#error-box { border: 1px solid var(--error-border-color) !important;
             background: var(--error-background-fill) !important;
             border-radius: 8px; padding: 8px 12px !important; }
#error-box, #error-box * { color: var(--error-text-color) !important; font-size: 14px; }

/* examples: outlined chips below the panel, always visible, one line on desktop */
#examples { gap: 12px; margin-top: 20px; }
#examples-title, #examples-title * { font-size: 14px; color: var(--ot-muted) !important; }
#examples-row { gap: 12px; flex-wrap: wrap; }
.example-chip { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important;
                white-space: nowrap; background: transparent !important;
                border: 1px solid var(--ot-line) !important; border-radius: 999px !important;
                box-shadow: none !important; font-size: 15px; padding: 8px 18px !important; }
.example-chip:hover:not(:disabled) { border-color: var(--color-accent) !important; }

/* small screens only: the two sides stack and the divider turns horizontal */
@media (max-width: 720px) {
  #panel { flex-wrap: wrap !important; }
  #src-col, #tgt-col { flex: 1 1 100% !important; }
  #swap-col { flex: 1 1 100% !important; max-width: none !important; padding: 8px 0 !important;
              background: linear-gradient(var(--ot-line), var(--ot-line)) center / 100% 1px no-repeat,
                          var(--ot-surface-2); }
  #examples-row, #header-row { flex-wrap: wrap; }
  #draft-notice, #draft-notice * { white-space: normal; }
}
"""

TITLE = "Offline Translator"
PRIVACY_NOTE = "Your text stays on this device and is not stored."
BADGE_LABEL = "On-device"
# A line-style lock icon drawn inline: no image file, no network request.
LOCK_SVG = ('<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>'
            '</svg>')
BADGE_HTML = (f'<span class="ot-badge" title="{PRIVACY_NOTE}">{LOCK_SVG}{BADGE_LABEL}'
              f'<span class="ot-sr">: {PRIVACY_NOTE}</span></span>')
DRAFT_NOTICE = "⚠ Machine draft: review before use."
STALE_NOTE = "*Text changed: press Translate to update.*"
INPUT_PLACEHOLDER = "Type or paste text…  (Ctrl+Enter to translate)"
TRANSLATE_LABEL = "Translate"
BUSY_LABEL = "Translating…"
COPY_LABEL = "Copy"
INTERNAL_ERROR = "Something went wrong while translating. Please try again."
NEAR_LIMIT = int(MAX_INPUT_CHARS * 0.9)     # counter turns amber from here, red above the limit

# Plain-words engine names; the model name is shown under each translation. Change only these
# words once the team has latency and quality numbers (e.g. "Faster" / "More accurate").
ENGINE_NAMES: dict[str, str] = {"gemma": "Our model", "marian": "Reference model"}

# Copy runs in the browser only (the text never goes back to the server) and confirms on the
# button. localhost is a secure context, so the Clipboard API works; the fallback covers plain
# http on another address.
COPY_JS = f"""(text) => {{
  const btn = document.querySelector('#copy-btn');
  const show = (label) => {{
    if (!btn) return;
    btn.textContent = label;
    setTimeout(() => {{ btn.textContent = '{COPY_LABEL}'; }}, 1500);
  }};
  if (!text) return [];
  if (navigator.clipboard && window.isSecureContext) {{
    navigator.clipboard.writeText(text).then(() => show('Copied ✓'), () => show('Copy failed'));
  }} else {{
    const area = document.createElement('textarea');
    area.value = text;
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try {{ ok = document.execCommand('copy'); }} catch (e) {{ ok = false; }}
    area.remove();
    show(ok ? 'Copied ✓' : 'Copy failed');
  }}
  return [];
}}"""

# Ctrl+Enter (Cmd+Enter on a Mac) presses Translate, but only while it is enabled.
SHORTCUT_JS = """() => {
  if (window.__otShortcut) return [];
  window.__otShortcut = true;
  document.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      const button = document.querySelector('#translate-btn');
      if (button && !button.disabled) { event.preventDefault(); button.click(); }
    }
  });
  return [];
}"""


# --- logic (no Gradio) ---------------------------------------------------------------------------

def language_choices() -> list[tuple[str, str]]:
    """(name, code) pairs of every language that appears as a source."""
    sources = {s for s, _ in SUPPORTED_DIRECTIONS}
    return [(name, code) for code, name in LANGUAGES.items() if code in sources]


def target_choices(source: str | None) -> list[tuple[str, str]]:
    """(name, code) pairs of the targets supported for `source` (Spanish→French is not)."""
    return [(LANGUAGES[t], t) for s, t in SUPPORTED_DIRECTIONS if s == source]


def pick_target(source: str | None, current: str | None) -> str | None:
    """Keep the current target if it is valid for `source`, else take the first valid one."""
    codes = [code for _, code in target_choices(source)]
    if current in codes:
        return current
    return codes[0] if codes else None


def char_count(text: str | None) -> tuple[int, bool]:
    """Characters counted after stripping, like validate_request; True if within the limit."""
    n = len((text or "").strip())
    return n, n <= MAX_INPUT_CHARS


def counter_text(text: str | None) -> str:
    """Markdown: plain below NEAR_LIMIT, *amber* near the limit, **red** above it (see UI_CSS)."""
    n, ok = char_count(text)
    if not ok:
        return f"**{n} / {MAX_INPUT_CHARS}: too long, remove {n - MAX_INPUT_CHARS}**"
    if n >= NEAR_LIMIT:
        return f"*{n} / {MAX_INPUT_CHARS}*"
    return f"{n} / {MAX_INPUT_CHARS}"


@dataclass(frozen=True)
class InputState:
    """What the UI derives from the input text after every change."""
    counter: str
    can_translate: bool       # Translate is disabled for empty or too long text
    meta: str                 # STALE_NOTE if a translation is shown for older text


def input_state(text: str | None, has_translation: bool) -> InputState:
    n, ok = char_count(text)
    return InputState(counter=counter_text(text), can_translate=n > 0 and ok,
                      meta=STALE_NOTE if has_translation else "")


def can_copy(translation: str | None) -> bool:
    """Copy is enabled only while a translation is shown."""
    return bool((translation or "").strip())


def engine_choices(engines: list[EngineInfo]) -> list[tuple[str, str]]:
    """(plain-words name, id) per engine; an engine without a plain name keeps its label."""
    return [(ENGINE_NAMES.get(e.id.value, e.label), e.id.value) for e in engines]


def idle_meta(engines: list[EngineInfo], engine: str | None) -> str:
    """The model line before a translation: the selected model's name."""
    return next((e.label for e in engines if e.id.value == engine), "")


def format_meta(result: TranslationResult, engines: list[EngineInfo]) -> str:
    labels = {e.id.value: e.label for e in engines}
    label = labels.get(result.engine.value, result.engine.value)
    return f"{label} · model {result.model_version} · {result.latency_ms:.0f} ms"


@dataclass(frozen=True)
class Outcome:
    """What the UI shows after one request. A failure always clears translation and meta."""
    translation: str
    meta: str
    error: str


def run_translation(service: TranslationService, engines: list[EngineInfo], text: str | None,
                    source: str | None, target: str | None, engine: str | None) -> Outcome:
    try:
        result = service.translate(text or "", source or "", target or "", engine or "")
    except TranslationError as err:
        return Outcome("", "", err.message)        # fixed template, never the user's text
    except Exception as err:                       # noqa: BLE001: the UI must stay usable
        logger.error("translation failed: %s", type(err).__name__)   # type only, never the text
        return Outcome("", "", INTERNAL_ERROR)
    return Outcome(result.translation, format_meta(result, engines), "")


# --- Gradio wiring -------------------------------------------------------------------------------

def _error_update(message: str) -> Any:
    return gr.update(value=message, visible=bool(message))


def build_ui(service: TranslationService) -> gr.Blocks:
    engines = service.engines()
    default_engine = next((e.id.value for e in engines if e.default), engines[0].id.value)
    private: dict[str, Any] = {"api_visibility": "private"}

    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        # Reading order: model → languages → type → Translate → read the result → examples.
        with gr.Row(elem_id="header-row"):
            with gr.Column(scale=4, min_width=0, elem_id="header-left"):
                gr.Markdown(f"# {TITLE}", elem_id="app-title")
                # The model name is shown once, under the translation (meta line), where it
                # records which model produced that result.
                with gr.Row(elem_id="engine-row"):
                    engine = gr.Radio(engine_choices(engines), value=default_engine,
                                      label="Engine", show_label=False, container=False,
                                      elem_id="engine-seg")
            with gr.Column(scale=1, min_width=0):
                gr.HTML(BADGE_HTML, padding=False, container=False, elem_id="offline-badge")

        with gr.Row(elem_id="panel", equal_height=True):
            with gr.Column(scale=1, min_width=0, elem_id="src-col"):
                # Both sides have the same structure: a 48 px top bar, then the text area.
                with gr.Row(elem_id="src-top"):
                    source = gr.Dropdown(language_choices(), value="en", label="From",
                                         show_label=False, container=False, elem_id="src-lang")
                text = gr.Textbox(label="Text to translate", show_label=False, container=False,
                                  lines=7, max_lines=14, placeholder=INPUT_PLACEHOLDER)
                with gr.Row(elem_id="src-bar"):
                    clear_btn = gr.Button("Clear", size="sm", scale=0, elem_id="clear-btn",
                                          elem_classes="ot-quiet")
                    counter = gr.Markdown(counter_text(""), elem_id="counter")
                    translate_btn = gr.Button(TRANSLATE_LABEL, variant="primary", scale=0,
                                              interactive=False, elem_id="translate-btn")
            with gr.Column(scale=0, min_width=56, elem_id="swap-col"):
                swap = gr.Button("⇄", elem_id="swap-btn")
            with gr.Column(scale=1, min_width=0, elem_id="tgt-col"):
                with gr.Row(elem_id="tgt-top"):
                    target = gr.Dropdown(target_choices("en"), value="es", label="To",
                                         show_label=False, container=False, elem_id="tgt-lang")
                    copy_btn = gr.Button(COPY_LABEL, size="sm", scale=0, interactive=False,
                                         elem_id="copy-btn", elem_classes="ot-quiet")
                output = gr.Textbox(label="Translation", show_label=False, container=False,
                                    interactive=False, lines=7, max_lines=14,
                                    placeholder="Translation appears here")
                error = gr.Markdown("", visible=False, elem_id="error-box")
                gr.Markdown(DRAFT_NOTICE, elem_id="draft-notice")
                # Below the notice: the selected model, plus version and time after a translation.
                meta = gr.Markdown(idle_meta(engines, default_engine), elem_id="meta")

        # Always visible (no layout jump), so several examples can be tried in a row.
        with gr.Column(elem_id="examples"):
            gr.Markdown("Examples (invented texts):", elem_id="examples-title")
            with gr.Row(elem_id="examples-row"):
                example_btns = [gr.Button(ex.label, size="sm", scale=0,
                                          elem_classes="example-chip") for ex in EXAMPLES]

        others = [swap, clear_btn, text, *example_btns]
        result_parts = [output, meta, error]

        def busy() -> list[Any]:
            return [gr.update(interactive=False, value=BUSY_LABEL), gr.update(interactive=False),
                    *(gr.update(interactive=False) for _ in others)]

        def ready(text_: str, output_: str) -> list[Any]:
            state = input_state(text_, has_translation=False)
            return [gr.update(interactive=state.can_translate, value=TRANSLATE_LABEL),
                    gr.update(interactive=can_copy(output_)),
                    *(gr.update(interactive=True) for _ in others)]

        def on_translate(text_: str, source_: str, target_: str, engine_: str) -> tuple[Any, ...]:
            outcome = run_translation(service, engines, text_, source_, target_, engine_)
            return (outcome.translation, outcome.meta or idle_meta(engines, engine_),
                    _error_update(outcome.error))

        def on_text(text_: str, output_: str, engine_: str) -> tuple[Any, ...]:
            state = input_state(text_, has_translation=bool(output_))
            return (state.counter, gr.update(interactive=state.can_translate),
                    state.meta or idle_meta(engines, engine_))

        def cleared_result(engine_: str) -> tuple[Any, ...]:
            return "", idle_meta(engines, engine_), _error_update("")

        def on_source(source_: str, target_: str, engine_: str) -> tuple[Any, ...]:
            return (gr.update(choices=target_choices(source_), value=pick_target(source_, target_)),
                    *cleared_result(engine_))

        def on_swap(source_: str, target_: str, text_: str, output_: str,
                    engine_: str) -> tuple[Any, ...]:
            new_source, new_target = target_, source_
            return (new_source,
                    gr.update(choices=target_choices(new_source),
                              value=pick_target(new_source, new_target)),
                    output_ if output_ else text_, *cleared_result(engine_))

        def on_example(example: Example, engine_: str) -> tuple[Any, ...]:
            return (example.source,
                    gr.update(choices=target_choices(example.source), value=example.target),
                    example.text, *cleared_result(engine_))

        controls = [translate_btn, copy_btn, *others]
        (translate_btn.click(busy, None, controls, queue=False, **private)
            .then(on_translate, [text, source, target, engine], result_parts,
                  show_progress_on=output, **private)
            .then(ready, [text, output], controls, queue=False, **private))
        text.change(on_text, [text, output, engine], [counter, translate_btn, meta],
                    queue=False, show_progress="hidden", **private)
        output.change(lambda o: gr.update(interactive=can_copy(o)), output, copy_btn,
                      queue=False, show_progress="hidden", **private)
        # A translation for other languages or another model must not stay on screen.
        source.input(on_source, [source, target, engine], [target, *result_parts], queue=False,
                     **private)
        target.input(cleared_result, engine, result_parts, queue=False, **private)
        engine.input(cleared_result, engine, result_parts, queue=False, **private)
        swap.click(on_swap, [source, target, text, output, engine],
                   [source, target, text, *result_parts], queue=False, **private)
        clear_btn.click(lambda e: ("", *cleared_result(e)), engine, [text, *result_parts],
                        queue=False, **private)
        copy_btn.click(None, output, None, js=COPY_JS, queue=False, **private)
        for btn, ex in zip(example_btns, EXAMPLES, strict=True):
            btn.click(lambda e, ex=ex: on_example(ex, e), engine,
                      [source, target, text, *result_parts],
                      queue=False, **private)
        demo.load(None, None, None, js=SHORTCUT_JS, **private)
    return demo
