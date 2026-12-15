"""M3 UI logic and examples, with the fake service only. No model, no network."""
from __future__ import annotations

import pytest

from offline_translator.app.contract import (LANGUAGES, MAX_INPUT_CHARS, SUPPORTED_DIRECTIONS,
                                             EngineId, TranslationResult, validate_request)
from offline_translator.app.examples import EXAMPLES
from offline_translator.app.fake import FakeTranslationService

gr = pytest.importorskip("gradio", reason="serve group not installed (uv sync)")
ui = pytest.importorskip("offline_translator.app.ui")

SECRET = "ZqX-private-sentence-7731"


@pytest.fixture
def service() -> FakeTranslationService:
    return FakeTranslationService()


def run(service: FakeTranslationService, text: str, source: str = "en", target: str = "es",
        engine: str = "gemma") -> ui.Outcome:
    return ui.run_translation(service, service.engines(), text, source, target, engine)


# --- languages and directions -------------------------------------------------------------------

def test_target_choices_are_only_supported_directions() -> None:
    for code in LANGUAGES:
        for _, target in ui.target_choices(code):
            assert (code, target) in SUPPORTED_DIRECTIONS
    assert [c for _, c in ui.target_choices("en")] == ["es", "fr"]
    assert [c for _, c in ui.target_choices("es")] == ["en"]
    assert [c for _, c in ui.target_choices("fr")] == ["en"]
    assert ui.target_choices(None) == []


def test_pick_target_keeps_valid_and_replaces_invalid() -> None:
    assert ui.pick_target("en", "fr") == "fr"
    assert ui.pick_target("es", "fr") == "en"       # Spanish→French is not supported
    assert ui.pick_target("fr", "fr") == "en"       # never the same language twice
    assert ui.pick_target(None, "en") is None


def test_swap_of_every_direction_is_supported() -> None:
    for source, target in SUPPORTED_DIRECTIONS:
        assert ui.pick_target(target, source) == source


# --- character counter --------------------------------------------------------------------------

def test_char_count_strips_like_validate_request() -> None:
    assert ui.char_count("  hi \n") == (2, True)
    assert ui.char_count(None) == (0, True)
    padded = "  " + "a" * MAX_INPUT_CHARS + "\n\n"
    assert ui.char_count(padded) == (MAX_INPUT_CHARS, True)
    assert validate_request(padded, "en", "es", "gemma")
    assert ui.char_count("a" * (MAX_INPUT_CHARS + 1)) == (MAX_INPUT_CHARS + 1, False)


def test_counter_text_is_plain_then_amber_then_red() -> None:
    assert ui.counter_text("abc") == f"3 / {MAX_INPUT_CHARS}"
    assert ui.counter_text("a" * (ui.NEAR_LIMIT - 1)) == f"{ui.NEAR_LIMIT - 1} / {MAX_INPUT_CHARS}"
    assert ui.counter_text("a" * ui.NEAR_LIMIT) == f"*{ui.NEAR_LIMIT} / {MAX_INPUT_CHARS}*"
    assert ui.counter_text("a" * MAX_INPUT_CHARS).startswith("*")
    too_long = ui.counter_text("a" * (MAX_INPUT_CHARS + 5))
    assert too_long.startswith("**") and "too long, remove 5" in too_long


# --- engines ------------------------------------------------------------------------------------

def test_engine_choices_use_plain_names(service: FakeTranslationService) -> None:
    assert ui.engine_choices(service.engines()) == [(ui.ENGINE_NAMES["gemma"], "gemma"),
                                                    (ui.ENGINE_NAMES["marian"], "marian")]


def test_idle_meta_names_the_selected_model(service: FakeTranslationService) -> None:
    engines = service.engines()
    assert ui.idle_meta(engines, "gemma") == "Gemma 3 270M + LoRA"
    assert ui.idle_meta(engines, "marian") == "OPUS-MT Marian"
    assert ui.idle_meta(engines, None) == ""


def test_engine_without_plain_name_keeps_its_label(monkeypatch: pytest.MonkeyPatch,
                                                   service: FakeTranslationService) -> None:
    monkeypatch.setattr(ui, "ENGINE_NAMES", {})
    assert ui.engine_choices(service.engines())[1] == ("OPUS-MT Marian", "marian")


# --- input state --------------------------------------------------------------------------------

def test_empty_input_disables_translate() -> None:
    for text in ("", "   \n", None):
        state = ui.input_state(text, has_translation=False)
        assert not state.can_translate and state.meta == ""


def test_text_enables_translate() -> None:
    state = ui.input_state("Hello", has_translation=False)
    assert state.can_translate
    assert state.counter == f"5 / {MAX_INPUT_CHARS}"
    assert ui.input_state("a" * MAX_INPUT_CHARS, False).can_translate


def test_too_long_input_disables_translate() -> None:
    state = ui.input_state("a" * (MAX_INPUT_CHARS + 1), has_translation=False)
    assert not state.can_translate and state.counter.startswith("**")


def test_copy_only_with_a_translation() -> None:
    assert not ui.can_copy("") and not ui.can_copy(None) and not ui.can_copy("  ")
    assert ui.can_copy("Hola")


def test_editing_text_marks_old_translation_as_stale() -> None:
    assert ui.input_state("Hello again", has_translation=True).meta == ui.STALE_NOTE
    assert ui.input_state("Hello again", has_translation=False).meta == ""


# --- translation outcome ------------------------------------------------------------------------

def test_success_shows_translation_and_meta(service: FakeTranslationService) -> None:
    outcome = run(service, "  Hello  ", engine="marian")
    assert outcome.translation.endswith(" Hello") and outcome.error == ""
    assert outcome.meta.startswith("OPUS-MT Marian · model fake · ") and outcome.meta.endswith(" ms")


def test_format_meta_uses_engine_label() -> None:
    engines = FakeTranslationService().engines()
    result = TranslationResult("Hola", EngineId.GEMMA, "v1", 1234.4)
    assert ui.format_meta(result, engines) == "Gemma 3 270M + LoRA · model v1 · 1234 ms"


@pytest.mark.parametrize(("text", "source", "target", "engine"), [
    ("", "en", "es", "gemma"),
    ("   \n ", "en", "es", "gemma"),
    ("Hola", "es", "es", "gemma"),
    ("Hola", "es", "fr", "gemma"),
    ("a" * (MAX_INPUT_CHARS + 1), "en", "es", "gemma"),
    ("Hello", "en", "es", "gpt"),
    (None, None, None, None),
])
def test_failure_clears_translation_and_meta(service: FakeTranslationService, text: str | None,
                                             source: str | None, target: str | None,
                                             engine: str | None) -> None:
    outcome = ui.run_translation(service, service.engines(), text, source, target, engine)
    assert outcome.translation == "" and outcome.meta == "" and outcome.error


def test_errors_never_contain_user_text(service: FakeTranslationService) -> None:
    for outcome in (run(service, SECRET * 100), run(service, SECRET, source="es", target="fr")):
        assert outcome.error and SECRET not in outcome.error


class _BrokenService(FakeTranslationService):
    def translate(self, text: str, source: str, target: str,
                  engine: str = EngineId.GEMMA) -> TranslationResult:
        raise RuntimeError(f"model crashed on {text}")


def test_unexpected_error_is_generic_and_not_logged_with_text(
        caplog: pytest.LogCaptureFixture) -> None:
    service = _BrokenService()
    outcome = run(service, SECRET)
    assert outcome == ui.Outcome("", "", ui.INTERNAL_ERROR)
    assert SECRET not in caplog.text


# --- examples -----------------------------------------------------------------------------------

def test_examples_are_valid_requests() -> None:
    for ex in EXAMPLES:
        assert validate_request(ex.text, ex.source, ex.target, "gemma") == ex.text


def test_examples_cover_all_directions_and_domains() -> None:
    assert {(ex.source, ex.target) for ex in EXAMPLES} == set(SUPPORTED_DIRECTIONS)
    assert {ex.domain for ex in EXAMPLES} == {"Medical", "Legal", "HR"}
    assert len({ex.label for ex in EXAMPLES}) == len(EXAMPLES)
    assert EXAMPLES[0].label == "Medical · EN → ES"
    assert max(len(ex.label) for ex in EXAMPLES) <= 18      # short enough for one line


# --- build_ui -----------------------------------------------------------------------------------

def test_build_ui_with_fake(service: FakeTranslationService) -> None:
    demo = ui.build_ui(service)
    assert isinstance(demo, gr.Blocks)
    config = str(demo.get_config_file())
    assert ui.DRAFT_NOTICE in config and ui.PRIVACY_NOTE in config
    assert "Machine draft: review before use" in ui.DRAFT_NOTICE
    assert "press **Translate**" in config
    assert config.count(ui.PRIVACY_NOTE) == 1           # privacy note once: under the title
    assert config.count("Gemma 3 270M + LoRA") == 1     # model name once: the line below the notice


def test_gradio_footer_is_hidden() -> None:
    assert "footer { display: none !important; }" in ui.UI_CSS


def test_copy_runs_in_the_browser_only() -> None:
    assert "navigator.clipboard" in ui.COPY_JS and "fetch(" not in ui.COPY_JS


def test_shortcut_only_presses_an_enabled_translate_button() -> None:
    assert "#translate-btn" in ui.SHORTCUT_JS and "!button.disabled" in ui.SHORTCUT_JS
    assert "fetch(" not in ui.SHORTCUT_JS


def test_page_has_a_fixed_max_width_and_sides_stack_only_on_small_screens() -> None:
    assert "max-width: 1280px" in ui.UI_CSS
    assert "#panel { gap: 0 !important; flex-wrap: nowrap !important;" in ui.UI_CSS
    assert "@media (max-width: 720px)" in ui.UI_CSS


def test_layout_rules_for_title_top_bars_and_bottom_row(service: FakeTranslationService) -> None:
    css = ui.UI_CSS
    assert "#src-top, #tgt-top { height: 48px !important;" in css      # same top bar on both sides
    assert "overflow: visible !important; max-height: none !important" in css   # title never scrolls
    assert "#clear-btn { padding-left: 0 !important; margin: 0 auto 0 0 !important; }" in css
    assert "gap: 16px !important" in css.split("#src-bar {", 1)[1].split("}", 1)[0]
    assert "src-top" in str(ui.build_ui(service).get_config_file())


def test_counter_cannot_push_translate_out_of_the_panel() -> None:
    # Gradio blocks are width: 100% by default; the counter must override it.
    rule = ui.UI_CSS.split("#counter { ", 1)[1].split("}", 1)[0]
    assert "width: auto !important" in rule and "flex: 0 1 auto" in rule


def test_theme_and_css_load_nothing_external() -> None:
    assert "@import" not in ui.UI_CSS and "url(" not in ui.UI_CSS
    theme_css = ui.UI_THEME._get_theme_css()
    assert "googleapis" not in theme_css and "@import" not in theme_css
    fonts = {font if isinstance(font, str) else font.name for font in ui.UI_THEME._font}
    assert fonts <= set(ui.SYSTEM_FONTS)


def test_successful_translation_logs_nothing(service: FakeTranslationService,
                                             caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    run(service, SECRET)
    assert SECRET not in caplog.text


def test_no_external_urls_in_ui_sources() -> None:
    import inspect

    from offline_translator.app import examples
    for module in (ui, examples):
        source = inspect.getsource(module)
        assert "http://" not in source and "https://" not in source
