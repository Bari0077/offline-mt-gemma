"""Old (frozen M1) and new (refactored) scripts behave identically, with models and data mocked.

Nothing is downloaded or loaded: `from_pretrained`, `load_from_disk`, `load_dataset`, the trainer
and the engines are replaced by fakes that record what they were asked to do.
"""
from __future__ import annotations

import itertools
import json
import os
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import datasets
import pytest
import transformers
import trl

import offline_translator.data
import offline_translator.engines
import offline_translator.training
from conftest import M1_REF, SCRIPTS

MLFLOW_ENV = ("PYTORCH_ENABLE_MPS_FALLBACK", "MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME")


# --------------------------------------------------------------------------- training
class FakeDataset:
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def select(self, indices: range) -> "FakeDataset":
        return FakeDataset(len(indices))


def capture_training(run_script, monkeypatch: pytest.MonkeyPatch, script: Path,
                     argv: list[str]) -> dict[str, Any]:
    rec: dict[str, Any] = {"loaded": []}

    class FakeTrainer:
        def __init__(self, **kwargs: Any) -> None:
            rec["kwargs"] = kwargs
            self.model = MagicMock()

        def train(self, resume_from_checkpoint: Any = None) -> None:
            rec["resume"] = resume_from_checkpoint

        def save_model(self, path: str) -> None:
            rec["saved"] = path

    def fake_model(model_id: str, **kwargs: Any) -> MagicMock:
        rec["model"] = (model_id, kwargs)
        return MagicMock(name="model")

    def fake_tokenizer(model_id: str, **kwargs: Any) -> MagicMock:
        rec["tokenizer"] = (model_id, kwargs)
        return MagicMock(name="tokenizer")

    def fake_load_from_disk(path: str) -> FakeDataset:
        rec["loaded"].append(path)
        return FakeDataset(1000 if path.endswith("/train") else 100)

    for key in MLFLOW_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tokenizer)
    for module in (trl, offline_translator.training):
        monkeypatch.setattr(module, "SFTTrainer", FakeTrainer)
    for module in (datasets, offline_translator.data):
        monkeypatch.setattr(module, "load_from_disk", fake_load_from_disk)

    run_script(script, argv)
    rec["env"] = {k: os.environ.get(k) for k in MLFLOW_ENV}
    kwargs = rec.pop("kwargs")
    rec["sft_config"] = kwargs["args"].to_dict()
    rec["lora_config"] = kwargs["peft_config"].to_dict()
    rec["datasets"] = (len(kwargs["train_dataset"]), len(kwargs["eval_dataset"]))
    rec["trainer_keys"] = sorted(kwargs)
    return rec


M1_CASES = {
    "cli_defaults": [],
    "pilot_4x8_eval250": ["--data-dir", "data/sft_10k", "--out-dir", "runs/pilot_10k",
                          "--batch-size", "4", "--grad-accum", "8", "--eval-steps", "250"],
    "smoke_resume": ["--max-steps", "50", "--max-train-samples", "300", "--resume", "--seed", "7",
                     "--rank", "8", "--lr", "3e-4", "--warmup-steps", "10", "--epochs", "2"],
}


@pytest.mark.parametrize("argv", M1_CASES.values(), ids=M1_CASES.keys())
def test_train_old_and_new_build_the_same_run(run_script, monkeypatch, tmp_path, argv) -> None:
    monkeypatch.chdir(tmp_path)
    old = capture_training(run_script, monkeypatch, M1_REF / "train.py", argv)
    new = capture_training(run_script, monkeypatch, SCRIPTS / "train.py", argv)
    assert new == old


def test_pilot_settings_have_m1_values(run_script, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    rec = capture_training(run_script, monkeypatch, SCRIPTS / "train.py",
                           M1_CASES["pilot_4x8_eval250"])
    c = rec["sft_config"]
    assert (c["learning_rate"], c["per_device_train_batch_size"], c["gradient_accumulation_steps"],
            c["warmup_steps"], c["lr_scheduler_type"], c["seed"]) == (1e-4, 4, 8, 200, "cosine", 42)
    assert (c["eval_strategy"], c["eval_steps"], c["save_strategy"]) == ("steps", 250, "steps")
    lora = rec["lora_config"]
    assert (lora["r"], lora["lora_alpha"], lora["lora_dropout"]) == (16, 32, 0.05)
    assert lora["target_modules"] == "all-linear"


def test_new_options(run_script, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    base = ["--batch-size", "4", "--grad-accum", "8"]
    ref = capture_training(run_script, monkeypatch, SCRIPTS / "train.py", base)
    eff = capture_training(run_script, monkeypatch, SCRIPTS / "train.py",
                           ["--batch-size", "4", "--effective-batch", "32"])
    assert eff == ref                                   # 4 x 8 either way

    doe = capture_training(run_script, monkeypatch, SCRIPTS / "train.py",
                           ["--batch-size", "4", "--effective-batch", "64", "--warmup-ratio", "0.1",
                            "--no-eval", "--no-checkpoints"])["sft_config"]
    assert doe["gradient_accumulation_steps"] == 16
    assert doe["warmup_steps"] == 0.1
    assert doe["eval_strategy"] == "no" and doe["save_strategy"] == "no"

    with pytest.raises(ValueError):
        capture_training(run_script, monkeypatch, SCRIPTS / "train.py",
                         ["--batch-size", "4", "--effective-batch", "30"])


# --------------------------------------------------------------------------- evaluation
class FakeEngine:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.init = (args, kwargs)

    def translate(self, texts: list[str], src: str, tgt: str, batch_size: int = 16) -> list[str]:
        # deterministic, partly correct output so scores are not trivial
        return [t if i % 2 else f"{tgt} {t[::-1]}" for i, t in enumerate(texts)]


class FakeFlores:
    def __init__(self, code: str, split: str) -> None:
        self.rows = [{"id": i, "text": f"{code} {split} sentence number {i} about the weather"}
                     for i in reversed(range(7))]

    def sort(self, key: str) -> "FakeFlores":
        self.rows.sort(key=lambda r: r[key])
        return self

    def __getitem__(self, key: str) -> list[str]:
        return [r[key] for r in self.rows]


def capture_eval(run_script, monkeypatch: pytest.MonkeyPatch, capsys, workdir: Path, script: Path,
                 argv: list[str], fake_engines_module: bool) -> dict[str, Any]:
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    calls: list = []

    def fake_load_dataset(repo: str, code: str, split: str) -> FakeFlores:
        calls.append((repo, code, split))
        return FakeFlores(code, split)

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    clock = itertools.count(start=0.0, step=0.25)
    monkeypatch.setattr(time, "perf_counter", lambda: next(clock))
    for name in ("GemmaEngine", "MarianEngine"):
        monkeypatch.setattr(offline_translator.engines, name, FakeEngine)
    modules: dict[str, types.ModuleType] = {}
    if fake_engines_module:       # the frozen M1 script imports `engines` from its own folder
        fake = types.ModuleType("engines")
        fake.Engine, fake.GemmaEngine, fake.MarianEngine = object, FakeEngine, FakeEngine
        modules["engines"] = fake

    capsys.readouterr()
    run_script(script, argv, modules)
    out = capsys.readouterr().out
    files = {p.relative_to(workdir).as_posix(): p.read_text(encoding="utf-8")
             for p in sorted(workdir.rglob("*")) if p.is_file()}
    return {"stdout": out, "files": files, "flores_calls": calls}


EVAL_CASES = {
    "marian_limit": ["--engine", "marian", "--name", "cmp", "--limit", "3"],
    "gemma_adapter": ["--engine", "gemma", "--adapter", "runs/x/final_adapter", "--name", "cmp",
                      "--batch-size", "2"],
}


@pytest.mark.parametrize("argv", EVAL_CASES.values(), ids=EVAL_CASES.keys())
def test_run_eval_old_and_new_give_identical_output(run_script, monkeypatch, capsys, tmp_path,
                                                    argv) -> None:
    old = capture_eval(run_script, monkeypatch, capsys, tmp_path / "old", M1_REF / "run_eval.py",
                       argv, fake_engines_module=True)
    new = capture_eval(run_script, monkeypatch, capsys, tmp_path / "new", SCRIPTS / "run_eval.py",
                       argv, fake_engines_module=False)
    assert new == old
    summary = json.loads(new["files"]["results/cmp/dev/summary.json"])
    assert [r["direction"] for r in summary["results"]] == ["en-es", "es-en", "en-fr", "fr-en"]
