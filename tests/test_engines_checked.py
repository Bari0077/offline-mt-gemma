"""engines.py: limit detection, Marian local folders and keep_loaded. Fake tokenizers/models only."""
from __future__ import annotations

import subprocess
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import offline_translator.engines as engines
from conftest import REPO
from offline_translator.engines import (Generated, GemmaEngine, MarianEngine, hit_limit,
                                        stop_token_ids)

PRE_STAGE_A = "13d1c41"     # engines.py before Stage A (translate() only)
GEMMA_EOS = [1, 106]
MARIAN_EOS, MARIAN_START = 0, 65000


class FakeBatch(dict):
    def to(self, device: str) -> "FakeBatch":
        return self


class FakeTokenizer:
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize: bool, add_generation_prompt: bool) -> str:
        return "<chat>" + messages[0]["content"]

    def __call__(self, texts, return_tensors: str, padding: bool, **kwargs) -> FakeBatch:
        n = len(texts)
        return FakeBatch(input_ids=torch.full((n, 3), 7), attention_mask=torch.ones((n, 3)))

    def batch_decode(self, rows, skip_special_tokens: bool) -> list[str]:
        special = {*GEMMA_EOS, 0, MARIAN_START}
        return ["  " + "  ".join(f"w{t}" for t in row.tolist() if t not in special) + " \n "
                for row in rows]


class FakeModel:
    """generate() returns scripted rows: prompt + new tokens (decoder-only) or start + tokens."""

    def __init__(self, rows: list[list[int]], eos, encoder_decoder: bool = False) -> None:
        self.rows = list(rows)
        self.encoder_decoder = encoder_decoder
        self.generation_config = SimpleNamespace(eos_token_id=eos)
        self.config = SimpleNamespace(eos_token_id=None)
        self.calls: list[dict] = []

    def to(self, device: str) -> "FakeModel":
        return self

    def eval(self) -> "FakeModel":
        return self

    def generate(self, input_ids, attention_mask, **kwargs):
        self.calls.append(kwargs)
        n = input_ids.shape[0]
        rows, self.rows = torch.tensor(self.rows[:n]), self.rows[n:]
        if self.encoder_decoder:
            return torch.cat([torch.full((n, 1), MARIAN_START), rows], dim=1)
        return torch.cat([input_ids, rows], dim=1)


GEMMA_ROWS = [[5, 6, 1, 0], [5, 5, 5, 5], [9, 106, 0, 0]]          # done, cut off, done
MARIAN_ROWS = [[5, MARIAN_EOS, MARIAN_START], [5, 5, 5]]           # done, cut off


def gemma_engine(cls=GemmaEngine, rows=GEMMA_ROWS):
    engine = cls.__new__(cls)
    engine.device, engine.max_new_tokens = "cpu", 4
    engine.tokenizer, engine.model = FakeTokenizer(), FakeModel(rows, GEMMA_EOS)
    return engine


# --- hit_limit / stop ids -----------------------------------------------------------------------

def test_hit_limit() -> None:
    assert hit_limit([5, 5, 5, 5], 4, {1}) is True
    assert hit_limit([5, 5, 1, 0], 4, {1}) is False          # EOS inside, then padding
    assert hit_limit([5, 5, 5, 1], 4, {1}) is False          # EOS exactly at the limit
    assert hit_limit([5, 1], 4, {1}) is False                # whole batch stopped early
    assert hit_limit([], 4, {1}) is False


def test_stop_token_ids_int_list_and_fallback() -> None:
    def model(gen, cfg):
        return SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=gen),
                               config=SimpleNamespace(eos_token_id=cfg))

    assert stop_token_ids(model([1, 106], 9)) == {1, 106}
    assert stop_token_ids(model(0, None)) == {0}
    assert stop_token_ids(model(None, 2)) == {2}
    assert stop_token_ids(model(None, None)) == set()


# --- translate_checked --------------------------------------------------------------------------

def test_gemma_translate_checked_flags_cut_off_rows() -> None:
    engine = gemma_engine()
    out = engine.translate_checked(["a", "b", "c"], "en", "es", batch_size=2)
    assert out == [Generated("w5 w6", False), Generated("w5 w5 w5 w5", True), Generated("w9", False)]
    assert all(c == {"max_new_tokens": 4, "do_sample": False} for c in engine.model.calls)


def test_gemma_translate_returns_texts_only() -> None:
    assert gemma_engine().translate(["a", "b", "c"], "en", "es") == ["w5 w6", "w5 w5 w5 w5", "w9"]


def marian_engine(monkeypatch: pytest.MonkeyPatch, module=engines, rows=MARIAN_ROWS, **kwargs):
    loads: list[tuple[str, str, dict]] = []

    def loader(kind: str, make):
        def from_pretrained(name: str, **kw):
            loads.append((kind, name, kw))
            return make()
        return SimpleNamespace(from_pretrained=from_pretrained)

    monkeypatch.setitem(module.__dict__, "AutoTokenizer", loader("tok", FakeTokenizer))
    monkeypatch.setitem(module.__dict__, "AutoModelForSeq2SeqLM",
                        loader("model", lambda: FakeModel(rows, MARIAN_EOS, encoder_decoder=True)))
    engine = module.MarianEngine(device="cpu", **kwargs)
    return engine, loads


def test_marian_translate_checked_skips_decoder_start(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = marian_engine(monkeypatch)
    engine.max_new_tokens = 3
    out = engine.translate_checked(["a", "b"], "en", "es")
    assert out == [Generated("w5", False), Generated("w5  w5  w5", True)]


def test_marian_defaults_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, loads = marian_engine(monkeypatch)
    assert engine.num_beams == 4 and engine.max_new_tokens == 256 and engine.model_dir is None
    engine._get("en", "es")
    engine._get("en", "fr")
    assert [(k, n, kw) for k, n, kw in loads] == [
        ("tok", "Helsinki-NLP/opus-mt-en-es", {}), ("model", "Helsinki-NLP/opus-mt-en-es", {}),
        ("tok", "Helsinki-NLP/opus-mt-en-fr", {}), ("model", "Helsinki-NLP/opus-mt-en-fr", {})]
    assert list(engine._loaded) == ["Helsinki-NLP/opus-mt-en-fr"]       # one at a time


def test_marian_local_dir_and_keep_loaded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for pair in ("en-es", "es-en"):
        (tmp_path / f"opus-mt-{pair}").mkdir()
    engine, loads = marian_engine(monkeypatch, model_dir=tmp_path, keep_loaded=True)
    engine._get("en", "es")
    engine._get("es", "en")
    engine._get("en", "es")                                             # no reload
    assert len(loads) == 4 and len(engine._loaded) == 2
    assert loads[0] == ("tok", str(tmp_path / "opus-mt-en-es"), {"local_files_only": True})
    assert loads[1] == ("model", str(tmp_path / "opus-mt-en-es"), {"local_files_only": True})


def test_marian_tokenizer_for_loads_direction(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, loads = marian_engine(monkeypatch)
    assert isinstance(engine.tokenizer_for("fr", "en"), FakeTokenizer)
    assert loads[0][1] == "Helsinki-NLP/opus-mt-fr-en"


def test_marian_missing_local_folder_names_it(monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path) -> None:
    engine, loads = marian_engine(monkeypatch, model_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="opus-mt-fr-en"):
        engine.translate(["x"], "fr", "en")
    assert loads == []


# --- same strings as before Stage A -------------------------------------------------------------

@pytest.fixture
def old_engines() -> types.ModuleType:
    try:
        source = subprocess.run(["git", "show", f"{PRE_STAGE_A}:src/offline_translator/engines.py"],
                                cwd=REPO, capture_output=True, check=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git or commit {PRE_STAGE_A} not available (e.g. code handed in as a ZIP); "
                    "cannot compare with engines.py before Stage A")
    module = types.ModuleType("engines_pre_stage_a")
    exec(compile(source, "engines_pre_stage_a.py", "exec"), module.__dict__)
    return module


def test_gemma_translate_identical_to_pre_stage_a(old_engines: types.ModuleType) -> None:
    texts = ["a", "b", "c"]
    new = gemma_engine().translate(texts, "en", "es", batch_size=2)
    old = gemma_engine(old_engines.GemmaEngine).translate(texts, "en", "es", batch_size=2)
    assert new == old


def test_marian_translate_identical_to_pre_stage_a(old_engines: types.ModuleType,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    new, _ = marian_engine(monkeypatch)
    old, _ = marian_engine(monkeypatch, module=old_engines)
    assert new.translate(["a", "b"], "en", "es") == old.translate(["a", "b"], "en", "es")
