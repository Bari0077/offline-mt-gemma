"""Child logic in-process with fake training/evaluation: divergence, metrics, adapter handling."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest

from offline_translator.doe import METRIC_COLUMNS
from offline_translator.doe_child import detect_divergence, finalize_adapter, run_child
from offline_translator.evaluation import DevResult, DirectionScore
from offline_translator.runspec import ChildSpec, TrainOutcome

NAN, INF = float("nan"), float("inf")


def hist(*losses: float, grad: float = 1.0) -> list[dict]:
    return [{"step": 5 * (i + 1), "loss": v, "grad_norm": grad} for i, v in enumerate(losses)]


@pytest.mark.parametrize("history,val_loss,expected", [
    (hist(3.0, 2.0, 1.5), 1.6, False),
    (hist(3.0, 5.0, 2.0), 1.6, False),                 # spike below 3x the first loss
    (hist(3.0, NAN), 1.6, True),
    (hist(3.0, INF), 1.6, True),
    (hist(3.0, 2.0, grad=NAN), 1.6, True),
    (hist(3.0, 2.0), NAN, True),
    (hist(2.0, 6.5), 1.6, True),                        # exploded: > 3 x 2.0
    ([], 1.6, False),
])
def test_detect_divergence(history, val_loss, expected) -> None:
    diverged, reason = detect_divergence(history, val_loss)
    assert diverged is expected
    assert bool(reason) is expected


def make_spec(tmp_path: Path) -> ChildSpec:
    return ChildSpec(run_id="b1_lr1e-3_bs16", mode="doe", attempt=1, lr=1e-3, effective_batch=16,
                     seed=1, block=1, n_train_examples=16_000, train_file="t.jsonl", validation="v",
                     attempt_dir=str(tmp_path / "attempt1"), adapter_dir=str(tmp_path / "adapter"),
                     metrics_path=str(tmp_path / "attempt1" / "metrics.json"),
                     spawned_at=time.time() - 30)


def fake_train(losses: list[float], val_loss: float):
    def train(spec: ChildSpec) -> TrainOutcome:
        tmp = Path(spec.attempt_dir) / "adapter_tmp"
        tmp.mkdir(parents=True)
        (tmp / "adapter_config.json").write_text("{}")
        return TrainOutcome(hist(*losses), val_loss, 1000, spec.spawned_at + 12.5, 500.0, 40.0, tmp,
                            "rev", {"optim": "adamw"}, 2048.0)
    return train


def scores(fail: set[str] = frozenset()) -> DevResult:
    out = [DirectionScore(k, 997, 0.0 if k in fail else 50.0, 0.0 if k in fail else 20.0,
                          math.nan if k in fail else 0.01, math.nan if k in fail else 100.0, k in fail)
           for k in ("en_es", "es_en", "en_fr", "fr_en")]
    return DevResult(out, "chrf-sig", "bleu-sig")


def test_success_writes_metrics_and_moves_adapter(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)
    metrics = run_child(spec, fake_train([3.0, 2.0], 1.8), lambda s, a, d: scores())
    on_disk = json.loads(Path(spec.metrics_path).read_text())
    assert on_disk == json.loads(json.dumps(metrics))
    assert set(METRIC_COLUMNS) <= set(metrics)
    assert metrics["chrf_mean"] == 50.0 and metrics["diverged"] is False
    assert metrics["sec_per_step"] == pytest.approx(0.5)
    assert metrics["load_seconds"] == pytest.approx(12.5)
    assert (Path(spec.adapter_dir) / "adapter_config.json").exists()
    assert not (Path(spec.attempt_dir) / "adapter_tmp").exists()


def test_eval_error_in_normal_run_fails_without_adapter(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)

    def broken(s, a, d):
        raise RuntimeError("generation failed")

    with pytest.raises(RuntimeError):
        run_child(spec, fake_train([3.0, 2.0], 1.8), broken)
    assert not Path(spec.adapter_dir).exists() and not Path(spec.metrics_path).exists()


def test_failed_directions_only_allowed_when_diverged(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)
    with pytest.raises(RuntimeError, match="non-diverged"):
        run_child(spec, fake_train([3.0, 2.0], 1.8), lambda s, a, d: scores({"en_fr"}))


def test_diverged_run_records_zero_scores(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)
    seen = {}

    def evaluate(s, a, diverged):
        seen["diverged"] = diverged
        return scores({"en_fr", "fr_en"})

    metrics = run_child(spec, fake_train([3.0, NAN], NAN), evaluate)
    assert seen["diverged"] is True
    assert metrics["diverged"] is True and "non-finite" in metrics["divergence_reason"]
    assert metrics["chrf_en_fr"] == 0.0 and metrics["bleu_fr_en"] == 0.0
    assert metrics["chrf_mean"] == 25.0
    assert metrics["failed_directions"] == ["en_fr", "fr_en"]
    assert Path(spec.adapter_dir).exists()


def test_finalize_replaces_old_adapter(tmp_path: Path) -> None:
    old, new = tmp_path / "adapter", tmp_path / "tmp"
    old.mkdir(); (old / "stale").write_text("x")
    new.mkdir(); (new / "fresh").write_text("y")
    finalize_adapter(new, old)
    assert sorted(p.name for p in old.iterdir()) == ["fresh"]


def test_child_spec_round_trip(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)
    spec.save(tmp_path / "spec.json")
    assert ChildSpec.load(tmp_path / "spec.json") == spec


@pytest.mark.parametrize("batch,accum", [(16, 4), (32, 8), (64, 16)])
def test_doe_training_settings(tmp_path: Path, batch: int, accum: int) -> None:
    """The child's SFTConfig: 4 x accumulation, 10 % warm-up, no eval/checkpoints, fp32, no MLflow."""
    from dataclasses import replace

    from offline_translator.training import build_sft_config, doe_settings
    spec = replace(make_spec(tmp_path), effective_batch=batch, seed=3)
    c = build_sft_config(doe_settings(spec), "mps", bf16=False).to_dict()
    assert (c["per_device_train_batch_size"], c["gradient_accumulation_steps"]) == (4, accum)
    assert (c["learning_rate"], c["warmup_steps"], c["lr_scheduler_type"], c["seed"]) == (1e-3, 0.1, "cosine", 3)
    assert (c["eval_strategy"], c["save_strategy"], c["report_to"]) == ("no", "no", [])
    assert (c["num_train_epochs"], c["max_steps"], c["bf16"], c["max_length"]) == (1.0, -1, False, 256)
