from __future__ import annotations

import csv
from pathlib import Path

import offline_translator.data
import offline_translator.engines
from conftest import SCRIPTS
from offline_translator.evaluation import SCORE_COLUMNS

DEV = {"en": ["Good morning.", "Thank you."], "es": ["Buenos días.", "Gracias."],
       "fr": ["Bonjour.", "Merci."]}


class FakeEngine:
    instances: list[tuple] = []

    def __init__(self, *args, **kwargs) -> None:
        FakeEngine.instances.append((type(self).__name__, args, kwargs))

    def translate(self, texts, src, tgt, batch_size=16):
        assert batch_size == 16
        return DEV[tgt][:len(texts)]


class FakeGemma(FakeEngine):
    pass


class FakeMarian(FakeEngine):
    pass


def test_baselines_csv(run_script, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(offline_translator.data, "load_flores_dev_set", lambda: DEV)
    monkeypatch.setattr(offline_translator.engines, "GemmaEngine", FakeGemma)
    monkeypatch.setattr(offline_translator.engines, "MarianEngine", FakeMarian)
    FakeEngine.instances.clear()
    run_script(SCRIPTS / "eval_baselines.py", [])

    with (tmp_path / "results/baselines/dev.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == ["system", "n_per_direction", *SCORE_COLUMNS, "eval_seconds",
                                 "chrf_signature", "bleu_signature"]
    assert [r["system"] for r in rows] == ["gemma_zeroshot", "opus_mt_marian"]
    assert all(float(r["chrf_mean"]) == 100.0 and r["n_per_direction"] == "2" for r in rows)
    assert all("nw:2" in r["chrf_signature"] for r in rows)
    (gemma, marian) = FakeEngine.instances
    assert gemma == ("FakeGemma", ("google/gemma-3-270m-it",), {"max_new_tokens": 256})
    assert marian == ("FakeMarian", (), {})
    assert (tmp_path / "results/baselines/hyps/opus_mt_marian/fr-en.hyp.txt").exists()
