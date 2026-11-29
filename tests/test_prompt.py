"""Training and inference use the identical prompt."""
from __future__ import annotations

import importlib.util
import sys

import pytest

from conftest import SCRIPTS
from offline_translator.common import MODEL_ID, build_prompt, user_messages
from offline_translator.engines import chat_prompt

EXAMPLE = {"source": "The clinic opens at nine.", "src_lang": "en", "tgt_lang": "es",
           "target": "La clínica abre a las nueve."}


@pytest.fixture
def training_example(monkeypatch: pytest.MonkeyPatch) -> dict:
    """One example formatted by the M1 data script (`prepare_data._format`)."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.delitem(sys.modules, "common", raising=False)
    spec = importlib.util.spec_from_file_location("prepare_data", SCRIPTS / "prepare_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._format(EXAMPLE)


def test_prompt_text() -> None:
    assert build_prompt("Hola", "es", "en") == (
        "Translate the following text from Spanish to English. Reply with the translation only.\n\nHola")


def test_training_prompt_equals_inference_messages(training_example: dict) -> None:
    assert training_example["prompt"] == user_messages(EXAMPLE["source"], "en", "es")
    assert training_example["completion"] == [{"role": "assistant", "content": EXAMPLE["target"]}]


def test_chat_template_training_equals_inference(training_example: dict) -> None:
    transformers = pytest.importorskip("transformers")
    try:   # tokenizer only (no model), from the local cache; never downloads
        tok = transformers.AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    except OSError:
        pytest.skip("Gemma tokenizer not in the local cache")
    inference = chat_prompt(tok, EXAMPLE["source"], "en", "es")
    train_prompt = tok.apply_chat_template(training_example["prompt"], tokenize=False,
                                           add_generation_prompt=True)
    full = tok.apply_chat_template(training_example["prompt"] + training_example["completion"],
                                   tokenize=False)
    assert inference == train_prompt
    assert full.startswith(inference)                       # loss is on what follows the prompt
    assert full[len(inference):].startswith(EXAMPLE["target"])
