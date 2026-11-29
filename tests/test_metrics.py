from __future__ import annotations

import pytest

from offline_translator.evaluation import copy_rate, make_metrics


def test_chrf_identical_strings_is_100() -> None:
    chrf, bleu = make_metrics()
    hyps = ["La clínica abre a las nueve.", "¿Dónde está la farmacia?"]
    assert chrf.corpus_score(hyps, [hyps]).score == pytest.approx(100.0)
    assert bleu.corpus_score(hyps, [hyps]).score == pytest.approx(100.0)
    assert "nw:2" in str(chrf.get_signature())               # chrF++ = word order 2


def test_copy_rate_detects_copies() -> None:
    src = ["Hello world.", "Good  morning", "Café", "Thanks"]
    hyp = ["Hello world.", "Good morning ", "Café", "Gracias"]   # spaces and NFC normalised
    assert copy_rate(src, hyp) == pytest.approx(0.75)


def test_copy_rate_edge_cases() -> None:
    assert copy_rate([], []) == 0.0
    assert copy_rate(["a"], ["b"]) == 0.0
    with pytest.raises(ValueError):
        copy_rate(["a"], [])
