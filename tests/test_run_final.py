"""scripts/run_final.py with the fake child: dry run, runs, resume, pre-flight checks, --report."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

import offline_translator.runner as runner
from conftest import REPO, SCRIPTS
from offline_translator.doe import RESULT_COLUMNS
from offline_translator.final import (estimate_runs, final_rows, final_run_id, load_final_config,
                                      read_sha_file)
from offline_translator.final_report import FALLBACK_COLUMNS, doe_point, gap_closed

FAKE_CHILD = Path(__file__).parent / "fake_child.py"
DOE_ROWS = [  # chosen combination, 12,800 examples; 0.1 / 0.12 s per example; one other combination
    {"run_id": f"b{b}_lr3e-4_bs16", "seed": b, "lr": "3e-4", "effective_batch": 16, "n_train_examples": 12800,
     "total_steps": 800, "train_seconds": 1280 + 256 * (b == 2), "load_seconds": 10 + b, "val_seconds": 50,
     "eval_seconds": 500, "chrf_mean": 47 + b / 10, "status": "ok"} for b in range(1, 6)
] + [{"run_id": "b1_lr1e-3_bs64", "seed": 1, "lr": "1e-3", "effective_batch": 64, "n_train_examples": 12800,
      "total_steps": 200, "train_seconds": 9999, "load_seconds": 99, "val_seconds": 99, "eval_seconds": 999,
      "chrf_mean": 40, "status": "ok"}]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/doe.yaml").write_text((REPO / "configs/doe.yaml").read_text())
    final_yaml = (REPO / "configs/final.yaml").read_text().replace("[25600, 51200, 102400]", "[16, 32]")
    (tmp_path / "configs/final.yaml").write_text(final_yaml)
    cfg = load_final_config(tmp_path / "configs/final.yaml")
    write_csv(tmp_path / "results/doe/results.csv", DOE_ROWS)
    (tmp_path / "results/baselines").mkdir(parents=True)
    (tmp_path / "results/baselines/dev.csv").write_text((REPO / "results/baselines/dev.csv").read_text())
    lines = []
    for n in cfg.sizes:
        path = cfg.train_file(n)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(n)))
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")
    Path(cfg.sha256_file).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.sha256_file).write_text("\n".join(lines) + "\n")

    monkeypatch.setenv("FAKE_CHILD_CALLS", str(tmp_path / "calls.txt"))
    monkeypatch.setenv("FAKE_CHILD_PLAN", "{}")
    monkeypatch.setattr(runner, "CHILD_CMD", [sys.executable, str(FAKE_CHILD)])
    spec = importlib.util.spec_from_file_location("run_final", SCRIPTS / "run_final.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    logged: list[dict] = []
    monkeypatch.setattr(module, "log_to_mlflow", logged.append)
    monkeypatch.setattr(module, "git_sha", lambda: "abc123")
    module.logged, module.cfg, module.config = logged, cfg, "configs/final.yaml"
    return module


def calls(tmp_path: Path) -> list[str]:
    p = tmp_path / "calls.txt"
    return p.read_text().splitlines() if p.exists() else []


def test_real_config_rows_and_estimate() -> None:
    cfg = load_final_config(REPO / "configs/final.yaml")
    assert (cfg.lr, cfg.effective_batch, cfg.seed, cfg.sizes) == (3e-4, 16, 1, (25600, 51200, 102400))
    runs = [r.run for r in final_rows(cfg)]
    assert [r.run_id for r in runs] == [final_run_id(n, 3e-4, 16, 1) for n in cfg.sizes]
    assert runs[0].run_id == "final_n25600_lr3e-4_bs16_s1"
    assert [(r.total_steps, r.warmup_steps, r.grad_accum, r.block) for r in runs] == \
        [(1600, 160, 4, 0), (3200, 320, 4, 0), (6400, 640, 4, 0)]
    est, note = estimate_runs(cfg, [{k: str(v) for k, v in r.items()} for r in DOE_ROWS])
    # slowest of the chosen combination: 1536 s / 12,800 = 0.12 s per example; load 15 s; val+eval 550 s
    assert est[0].minutes == pytest.approx((15 + 550 + 0.12 * 25600) / 60)
    assert est[2].timeout_min == math.ceil(2 * (15 + 550 + 0.12 * 102400) / 60)
    assert "b2_lr3e-4_bs16" in note and "of 5" in note


def test_min_timeout() -> None:
    cfg = load_final_config(REPO / "configs/final.yaml")
    fast = [{**{k: str(v) for k, v in DOE_ROWS[0].items()}, "train_seconds": "1"}]
    est, _ = estimate_runs(cfg, fast)
    assert est[0].timeout_min == 120


def test_dry_run_starts_nothing(cli, tmp_path: Path, capsys) -> None:
    monkey_sha = cli.git_sha
    cli.git_sha = lambda: "abc123-dirty"           # the dry run does not even need a clean tree
    assert cli.main(["--config", cli.config, "--dry-run"]) == 0
    cli.git_sha = monkey_sha
    out = capsys.readouterr().out
    assert "final_n16_lr3e-4_bs16_s1" in out and "nothing started" in out
    assert calls(tmp_path) == [] and not (tmp_path / "results/final/learning_curve.csv").exists()


def test_runs_resume_and_schema(cli, tmp_path: Path) -> None:
    assert cli.main(["--config", cli.config]) == 0
    out = rows(tmp_path / "results/final/learning_curve.csv")
    assert list(out[0]) == RESULT_COLUMNS
    assert [(r["run_id"], r["n_train_examples"], r["seed"], r["block"], r["git_sha"]) for r in out] == [
        ("final_n16_lr3e-4_bs16_s1", "16", "1", "0", "abc123"),
        ("final_n32_lr3e-4_bs16_s1", "32", "1", "0", "abc123")]
    for n in (16, 32):
        run_dir = tmp_path / f"runs/final/final_n{n}_lr3e-4_bs16_s1"
        spec = json.loads((run_dir / "attempt1/spec.json").read_text())
        assert (spec["train_file"], spec["validation"]) == (f"data/final/train_{n}.jsonl", "data/sft_full/validation")
        assert (spec["mode"], spec["max_steps"], spec["dev_limit"], spec["val_limit"]) == ("final", -1, None, None)
        assert (run_dir / "adapter/adapter_model.safetensors").exists()
    assert [p["experiment"] for p in cli.logged] == ["m2-final"] * 2
    assert cli.main(["--config", cli.config]) == 0                   # resume: nothing re-run
    assert len(calls(tmp_path)) == 2


def test_failure_retry_and_only(cli, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_CHILD_PLAN", json.dumps({"final_n32_lr3e-4_bs16_s1": ["crash", "ok"]}))
    assert cli.main(["--config", cli.config, "--only", "final_n32_lr3e-4_bs16_s1"]) == 0
    assert [r["attempt"] for r in rows(tmp_path / "results/final/learning_curve.csv")] == ["2"]
    assert rows(tmp_path / "results/final/failures.csv")[0]["status"] == "crash"
    with pytest.raises(SystemExit, match="no such run_id"):
        cli.main(["--config", cli.config, "--only", "final_n99_lr3e-4_bs16_s1"])


def test_refuses_dirty_tree_and_other_sha(cli, tmp_path: Path) -> None:
    cli.git_sha = lambda: "abc123-dirty"
    with pytest.raises(SystemExit, match="uncommitted"):
        cli.main(["--config", cli.config])
    cli.git_sha = lambda: "abc123"
    assert cli.main(["--config", cli.config, "--only", "final_n16_lr3e-4_bs16_s1"]) == 0
    cli.git_sha = lambda: "def456"
    with pytest.raises(SystemExit, match="Never mix code versions"):
        cli.main(["--config", cli.config])
    assert calls(tmp_path) == ["final_n16_lr3e-4_bs16_s1 1 ok"]


def test_refuses_bad_subset(cli, tmp_path: Path) -> None:
    path = cli.cfg.train_file(32)
    path.write_text(path.read_text() + "{}\n")
    with pytest.raises(SystemExit, match="does not match"):
        cli.main(["--config", cli.config])
    path.unlink()
    with pytest.raises(SystemExit, match="make_final_subsets"):
        cli.main(["--config", cli.config])
    assert calls(tmp_path) == []


def test_sha_file_format(tmp_path: Path) -> None:
    p = tmp_path / "s.txt"
    p.write_text("aa  data/final/train_16.jsonl\nbb  data/final/train_32.jsonl\n")
    assert read_sha_file(p) == {"data/final/train_16.jsonl": "aa", "data/final/train_32.jsonl": "bb"}


def test_report(cli, tmp_path: Path) -> None:
    assert cli.main(["--config", cli.config]) == 0
    assert cli.main(["--config", cli.config, "--report"]) == 0
    out = rows(tmp_path / "results/final/fallback.csv")
    assert list(out[0]) == FALLBACK_COLUMNS
    assert [r["direction"] for r in out[:5]] == ["en_es", "es_en", "en_fr", "fr_en", "mean"]
    assert len(out) == 10
    final = rows(tmp_path / "results/final/learning_curve.csv")[0]
    mean = out[4]
    z, m = float(mean["chrf_zeroshot"]), float(mean["chrf_marian"])
    assert (z, m) == (33.5227, 60.6461)
    assert float(mean["chrf_final"]) == float(final["chrf_mean"])
    assert float(mean["gap_closed"]) == pytest.approx(round((float(final["chrf_mean"]) - z) / (m - z), 4))
    assert (tmp_path / "results/final/learning_curve.pdf").read_bytes().startswith(b"%PDF")


def test_report_without_final_runs(cli, tmp_path: Path, capsys) -> None:
    assert cli.main(["--config", cli.config, "--report"]) == 0
    assert "no successful run" in capsys.readouterr().out
    assert rows(tmp_path / "results/final/fallback.csv") == []
    assert (tmp_path / "results/final/learning_curve.pdf").exists()


def test_gap_closed_and_doe_point() -> None:
    assert gap_closed(40, 30, 50) == 0.5
    assert gap_closed(60, 30, 50) == 1.5                 # beyond Marian: no clipping
    assert math.isnan(gap_closed(40, 30, 30))
    point = doe_point([{k: str(v) for k, v in r.items()} for r in DOE_ROWS[:5]])
    assert (point.n_train_examples, point.n_seeds, point.seed1_chrf) == (12800, 5, 47.1)
    assert point.mean == pytest.approx(47.3)
    assert point.sd == pytest.approx(0.158114, rel=1e-5)  # sample SD of 47.1 ... 47.5
