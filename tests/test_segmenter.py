"""app/segmenter.py: sentence segments, line handling, PDF joins, long sentences. Pure Python."""
from __future__ import annotations

import unicodedata

import pytest

from offline_translator.app.segmenter import (PDF_JOIN_MIN_CHARS, Line, has_letters, join,
                                              join_pieces, join_wrapped_lines, plan, segments,
                                              split_long)

MAX = 128


def segs(text: str, max_len: int = MAX, length=len) -> list[str]:
    return segments(plan(text, max_len, length))


def roundtrip(text: str, max_len: int = MAX) -> str:
    lines = plan(text, max_len)
    return join(lines, segments(lines))


def words(text: str) -> int:
    return len(text.split())


# --- sentences ----------------------------------------------------------------------------------

def test_short_lines_are_split_into_sentences_too() -> None:
    assert segs("Hello there. How are you?") == ["Hello there.", "How are you?"]


@pytest.mark.parametrize("text, expected", [
    ("Dr. Smith arrived late. He sat down.", ["Dr. Smith arrived late.", "He sat down."]),
    ("Mr. and Mrs. Brown live here. They are kind.",
     ["Mr. and Mrs. Brown live here.", "They are kind."]),
    ("La Sra. García llegó tarde. Nadie la esperaba.",
     ["La Sra. García llegó tarde.", "Nadie la esperaba."]),
    ("El Dr. Pérez y la Dra. Ruiz trabajan aquí. Son médicos.",
     ["El Dr. Pérez y la Dra. Ruiz trabajan aquí.", "Son médicos."]),
    ("M. Dupont est arrivé. Il est reparti aussitôt.",
     ["M. Dupont est arrivé.", "Il est reparti aussitôt."]),
    ("Mme Martin et Mlle. Roux sont là. Elles attendent.",
     ["Mme Martin et Mlle. Roux sont là.", "Elles attendent."]),
    ("J. K. Rowling wrote it.", ["J. K. Rowling wrote it."]),
    ("Use it, e.g. Monday or Tuesday. Then stop.", ["Use it, e.g. Monday or Tuesday.", "Then stop."]),
])
def test_abbreviations_and_initials(text: str, expected: list[str]) -> None:
    assert segs(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Take 2.5 mg twice a day. Then rest.", ["Take 2.5 mg twice a day.", "Then rest."]),
    ("Tome 2,5 mg dos veces al día. Luego descanse.",
     ["Tome 2,5 mg dos veces al día.", "Luego descanse."]),
    ("It costs 3.99 euros.", ["It costs 3.99 euros."]),
])
def test_decimals(text: str, expected: list[str]) -> None:
    assert segs(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("The event is on 15.12.2026 in Madrid. Tickets are free.",
     ["The event is on 15.12.2026 in Madrid.", "Tickets are free."]),
    ("It was moved to Dec. 15 at noon. Nobody came.",
     ["It was moved to Dec. 15 at noon.", "Nobody came."]),
    ("Llegó el 15 dic. de 2026. Hacía frío.", ["Llegó el 15 dic. de 2026.", "Hacía frío."]),
    ("Le 17 déc. 2026, nous présentons. Venez !", ["Le 17 déc. 2026, nous présentons.", "Venez !"]),
    ("Due 12/17/2026. Be on time.", ["Due 12/17/2026.", "Be on time."]),
])
def test_dates(text: str, expected: list[str]) -> None:
    assert segs(text) == expected


def test_numbered_and_bulleted_lists_keep_markers_outside_the_model() -> None:
    text = "1. Open the box.\n2) Remove the cover.\n  - Keep the screws.\n• Done."
    lines = plan(text, MAX)
    assert segments(lines) == ["Open the box.", "Remove the cover.", "Keep the screws.", "Done."]
    assert [line.prefix for line in lines] == ["1. ", "2) ", "  - ", "• "]
    assert join(lines, ["A", "B", "C", "D"]) == "1. A\n2) B\n  - C\n• D"


def test_inline_numbers_do_not_split() -> None:
    assert segs("Steps: 1. Open 2. Close") == ["Steps: 1. Open 2. Close"]
    assert segs("2.5 mg daily") == ["2.5 mg daily"]                     # not a list marker


@pytest.mark.parametrize("text, expected", [
    ("¿Vienes mañana? ¡Claro que sí!", ["¿Vienes mañana?", "¡Claro que sí!"]),
    ("¿Vienes? dijo ella.", ["¿Vienes? dijo ella."]),
    ("Hola. ¿Qué tal? Bien.", ["Hola.", "¿Qué tal?", "Bien."]),
    ("¡Qué sorpresa, Sr. López! Pase.", ["¡Qué sorpresa, Sr. López!", "Pase."]),
])
def test_spanish_inverted_marks(text: str, expected: list[str]) -> None:
    assert segs(text) == expected


def test_quotes_and_ellipsis() -> None:
    assert segs('Wait... What happened? "Nothing." She left.') == [
        "Wait...", "What happened?", '"Nothing."', "She left."]
    assert segs("Il a dit « oui. » Puis il est parti.") == ["Il a dit « oui. »",
                                                             "Puis il est parti."]
    assert segs("Il a dit « oui. »\u00a0Puis il est parti.") == ["Il a dit « oui. »",
                                                                  "Puis il est parti."]


# --- long sentences -----------------------------------------------------------------------------

def test_long_sentence_without_full_stop_is_split_at_clauses_then_words() -> None:
    text = "this clause goes on, " * 12 + "and ends here"
    pieces = segs(text, max_len=60)
    assert len(pieces) > 1 and all(len(p) <= 60 for p in pieces)
    assert " ".join(pieces) == text
    no_punctuation = " ".join(["word"] * 100)
    pieces = segs(no_punctuation, max_len=50)
    assert all(len(p) <= 50 for p in pieces) and " ".join(pieces) == no_punctuation


def test_max_len_only_limits_single_sentences() -> None:
    text = "One. Two. Three."
    assert segs(text, max_len=5) == ["One.", "Two.", "Three."]
    assert segs("alpha beta gamma delta", max_len=2, length=words) == ["alpha beta", "gamma delta"]


def test_dash_and_semicolon_boundaries() -> None:
    text = "first part here; second part here — third part here"
    assert segs(text, max_len=20) == ["first part here;", "second part here —", "third part here"]


def test_unsplittable_word_stays_one_piece() -> None:
    word = "x" * 300
    assert split_long(word, 100) == [(word, "")]
    assert segs(word, max_len=100) == [word]


def test_split_long_halving_for_retry() -> None:
    sentence = "Hi, hi, hi, hi, hi, hi, hi, hi."
    pieces = split_long(sentence, len(sentence) // 2)
    assert len(pieces) == 2 and all(len(p) <= len(sentence) // 2 for p, _ in pieces)
    assert join_pieces(pieces, [p for p, _ in pieces]) == sentence


# --- lines, whitespace, normalization -----------------------------------------------------------

def test_lines_and_empty_lines_are_kept() -> None:
    text = "Hello.\n\nNew paragraph. Second sentence.\n\n\nEnd!"
    lines = plan(text, MAX)
    assert len(lines) == 6 and lines[1] == Line(prefix="")
    assert join(lines, ["A", "B", "C", "D"]) == "A\n\nB C\n\n\nD"


def test_lines_without_letters_pass_through() -> None:
    text = "---\n2026\n  \nOK."
    lines = plan(text, MAX)
    assert segments(lines) == ["OK."]
    assert join(lines, ["Vale."]) == "---\n2026\n  \nVale."


def test_crlf_and_trailing_whitespace() -> None:
    lines = plan("One.  Two. \r\nThree.\rFour.", MAX)
    assert segments(lines) == ["One.", "Two.", "Three.", "Four."]
    assert join(lines, ["1", "2", "3", "4"]) == "1  2 \n3\n4"


def test_segments_are_normalized() -> None:
    decomposed = "Café au lait.  Très   bon."
    assert segs(decomposed) == ["Café au lait.", "Très bon."]
    assert all(unicodedata.is_normalized("NFC", s) for s in segs(decomposed))


@pytest.mark.parametrize("text", [
    "Hello there. How are you?",
    "1. Open the box.\n2) Remove the cover.\n\n  - Keep the screws.  ",
    "¿Vienes mañana? ¡Claro que sí! ¿Vienes? dijo ella.",
    "Dr. Smith took 2.5 mg on 15.12.2026.\n---\nM. Dupont est arrivé.",
    "Crème brûlée. Niño.\n\nEnd.",
    "this clause goes on, " * 12 + "and ends here",
])
def test_join_of_identity_equals_nfc_input(text: str) -> None:
    assert roundtrip(text, max_len=60) == unicodedata.normalize("NFC", text)


def test_join_checks_count() -> None:
    lines = plan("One. Two.", MAX)
    with pytest.raises(ValueError):
        join(lines, ["only one"])


def test_has_letters() -> None:
    assert has_letters("ñ") and has_letters("2 mg") and not has_letters("--- 2026 …")


# --- PDF line breaks ----------------------------------------------------------------------------

LONG = "This line was copied from a PDF document and it breaks"          # 54 characters


def test_pdf_line_break_inside_sentence_is_joined() -> None:
    assert len(LONG) >= PDF_JOIN_MIN_CHARS
    assert segs(LONG + "\nin the middle of the sentence. Next one.") == [
        LONG + " in the middle of the sentence.", "Next one."]


def test_pdf_join_chains_over_several_lines() -> None:
    third = "and continues here."
    second = "again somewhere in the middle of this very long sentence"
    assert join_wrapped_lines([LONG, second, third]) == [f"{LONG} {second} {third}"]


@pytest.mark.parametrize("lines", [
    ["Short line", "stays apart."],                                   # under 50 characters
    [LONG + ".", "next line starts lowercase."],                      # ends a sentence
    [LONG + "?", "next line starts lowercase."],
    [LONG + ' it said."', "next line starts lowercase."],
    [LONG, "Next line starts uppercase."],
    [LONG, ""],                                                       # empty line
    [LONG, "2. next item"],
    ["- " + LONG, "continues in lowercase."],                         # list item
    ["1. " + LONG, "continues in lowercase."],
])
def test_pdf_join_does_not_apply(lines: list[str]) -> None:
    assert join_wrapped_lines(lines) == lines
