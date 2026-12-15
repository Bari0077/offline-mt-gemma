"""Split input into sentence segments for translation and join the translations back in order.

Pure Python, no torch. Rules:
- Lines and empty lines are kept. A line break inside a sentence (text copied from a PDF) is joined:
  a line of at least 50 characters that does not end with sentence punctuation is joined to the
  next line with a space when the next line starts with a lowercase letter. List items are not.
- Indentation and list markers (`1.`, `2)`, `-`, `*`, `•`) stay outside the model, as do lines
  without letters.
- Every line is split at sentence ends: one sentence per segment (the model was trained and
  evaluated mostly on single sentences). A sentence longer than `max_len` is split at clause
  punctuation, then at spaces.
- Each segment is normalized with `common.normalize` (NFC, single spaces). The whitespace between
  segments is kept, so `join(plan(x), segments(plan(x))) == NFC(x)` for text without PDF line
  breaks and without repeated spaces inside a sentence.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from offline_translator.common import normalize

Length = Callable[[str], int]

PDF_JOIN_MIN_CHARS = 50
CLOSERS = "\"”»)]’'"
_CLOSE = r"(?:[" + "\"”»)\\]’'" + r"]|[ \u00a0\u202f]»)*"     # French: "oui. »" (space before »)
OPENERS = "¿¡\"“«‘'(["
# Title abbreviations followed by a name (case-sensitive): no sentence break after them.
ABBREVIATIONS = frozenset({
    "Mr", "Mrs", "Ms", "Mx", "Dr", "Prof", "St", "Mt", "Jr", "Sr", "Gen", "Col", "Capt", "Lt",
    "Rev", "Hon", "Fig", "No", "vs",                                         # English
    "Sra", "Srta", "Sres", "Sras", "Dra", "Dña", "Ud", "Uds", "Lic", "Ing", "Arq", "Excmo",
    "Excma", "Nº",                                                           # Spanish
    "MM", "Mme", "Mmes", "Mlle", "Mlles", "Me", "Pr", "Dre", "Mgr",          # French
})

_MARKER = re.compile(r"^(\s*)((?:\d{1,3}[.)]|[-*•·–])\s+)?")
_SENTENCE_END = re.compile(r"(?:\.\.\.|[.!?…])+" + _CLOSE + r"(?=(\s+)(\S))")
_ENDS_WITH_SENTENCE_PUNCT = re.compile(r"[.!?…]" + _CLOSE + r"$")
_CLAUSE_END = re.compile(r"(?:[,;:]|\s[–—])(?=(\s+)\S)")
_WORD = re.compile(r"(\S+)(\s*)")


@dataclass(frozen=True)
class Line:
    """One output line: prefix + (segment + separator)* + suffix. Prefix and suffix are verbatim."""

    prefix: str
    segments: tuple[str, ...] = ()
    separators: tuple[str, ...] = ()       # whitespace after each segment; the last one is ""
    suffix: str = ""


def has_letters(text: str) -> bool:
    return any(c.isalpha() for c in text)


def is_list_item(line: str) -> bool:
    return _MARKER.match(line).group(2) is not None


# --- PDF line breaks ----------------------------------------------------------------------------

def _continues(previous: str, line: str) -> bool:
    body = previous.strip()
    first = line.lstrip()[:1]
    return (len(body) >= PDF_JOIN_MIN_CHARS and not is_list_item(previous)
            and not _ENDS_WITH_SENTENCE_PUNCT.search(body) and first.islower())


def join_wrapped_lines(lines: list[str]) -> list[str]:
    """Join lines broken inside a sentence (PDF copy) with a single space."""
    out: list[str] = []
    for line in lines:
        if out and _continues(out[-1], line):
            out[-1] = out[-1].rstrip() + " " + line.lstrip()
        else:
            out.append(line)
    return out


# --- sentences ----------------------------------------------------------------------------------

def _word_before(text: str, end: int) -> str:
    start = end
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return text[start:end].lstrip(OPENERS)


def _is_abbreviation(word: str) -> bool:
    return (word in ABBREVIATIONS
            or (len(word) == 1 and word.isalpha() and word.isupper())   # initials, French "M."
            or (word.isdigit() and len(word) <= 3)                      # inline list "1. Open"
            or "." in word)                                             # e.g. / U.S. / EE.UU.


def _is_break(text: str, match: re.Match[str]) -> bool:
    following = match.group(2)
    if not (following.isupper() or following in OPENERS):
        return False                          # lowercase, digit (dates "Dec. 15"), other
    if match.group(0).rstrip(CLOSERS + " \u00a0\u202f") != ".":
        return True                           # ! ? … ... and combinations
    return not _is_abbreviation(_word_before(text, match.start()))


def split_sentences(text: str) -> list[tuple[str, str]]:
    """(sentence, whitespace after it) pairs; text must not start or end with whitespace."""
    out: list[tuple[str, str]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        if _is_break(text, match):
            out.append((text[start:match.end()], match.group(1)))
            start = match.end() + len(match.group(1))
    out.append((text[start:], ""))
    return out


# --- long sentences -----------------------------------------------------------------------------

def _units(text: str, pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    start = 0
    for match in pattern.finditer(text):
        out.append((text[start:match.end()], match.group(1)))
        start = match.end() + len(match.group(1))
    out.append((text[start:], ""))
    return out


def _pack(units: list[tuple[str, str]], max_len: int, length: Length) -> list[tuple[str, str]]:
    packed: list[tuple[str, str]] = []
    current, current_sep = "", ""
    for piece, sep in units:
        if current and length(normalize(current + current_sep + piece)) <= max_len:
            current, current_sep = current + current_sep + piece, sep
            continue
        if current:
            packed.append((current, current_sep))
        current, current_sep = piece, sep
    if current:
        packed.append((current, current_sep))
    return packed


def split_long(text: str, max_len: int, length: Length = len) -> list[tuple[str, str]]:
    """Pieces of at most `max_len` where possible: clause punctuation first, then spaces.

    A single word longer than `max_len` stays one piece. Returns (piece, whitespace after it).
    """
    if length(normalize(text)) <= max_len:
        return [(text, "")]
    out: list[tuple[str, str]] = []
    for piece, sep in _pack(_units(text, _CLAUSE_END), max_len, length):
        if length(normalize(piece)) <= max_len:
            out.append((piece, sep))
            continue
        words = _pack([(m.group(1), m.group(2)) for m in _WORD.finditer(piece)], max_len, length)
        words[-1] = (words[-1][0], sep)
        out += words
    return out


# --- plan / join --------------------------------------------------------------------------------

def _plan_line(line: str, max_len: int, length: Length) -> Line:
    prefix = _MARKER.match(line).group(0)
    rest = line[len(prefix):]
    body = rest.rstrip()
    if not has_letters(body):
        return Line(prefix=line)                              # empty, "---", "2026": verbatim
    segments: list[str] = []
    separators: list[str] = []
    for sentence, sentence_sep in split_sentences(body):
        pieces = split_long(sentence, max_len, length)
        for piece, sep in pieces:
            segments.append(normalize(piece))
            separators.append(sep)
        separators[-1] = sentence_sep
    return Line(prefix, tuple(segments), tuple(separators), rest[len(body):])


def plan(text: str, max_len: int, length: Length = len) -> list[Line]:
    """Split text into lines of segments; `length` measures a segment (e.g. in tokens)."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return [_plan_line(line, max_len, length) for line in join_wrapped_lines(text.split("\n"))]


def segments(lines: list[Line]) -> list[str]:
    return [segment for line in lines for segment in line.segments]


def join(lines: list[Line], translations: list[str]) -> str:
    """Put one translation per segment back in place, in order."""
    if len(translations) != sum(len(line.segments) for line in lines):
        raise ValueError("number of translations does not match the number of segments")
    it = iter(translations)
    out: list[str] = []
    for line in lines:
        parts = [line.prefix]
        for sep in line.separators:
            parts += [next(it), sep]
        parts.append(line.suffix)
        out.append("".join(parts))
    return "\n".join(out)


def join_pieces(pieces: list[tuple[str, str]], translations: list[str]) -> str:
    """Join translated pieces of one segment (from `split_long`) with single spaces."""
    if len(translations) != len(pieces):
        raise ValueError("number of translations does not match the number of pieces")
    return " ".join(t for t in translations if t)
