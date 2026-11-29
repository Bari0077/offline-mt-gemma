"""Parent orchestration with real subprocesses running tests/fake_child.py (no model)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

from conftest import REPO
from offline_translator.doe import (FAILURE_COLUMNS, METRIC_COLUMNS, RESULT_COLUMNS, load_doe_config,
                                    make_design)
from offline_translator.runner import Context, append_csv, make_mode, mlflow_payload, run_rows

FAKE_CHILD = Path(__file__).parent / "fake_child.py"


class Harness:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        self.calls_file = tmp_path / "calls.txt"
        monkeypatch.setenv("FAKE_CHILD_CALLS", str(self.calls_file))
        self.monkeypatch = monkeypatch
        self.cfg = load_doe_config(REPO / "configs" / "doe.yaml")
        self.mode = make_mode("doe", self.cfg)
        self.rows = make_design(self.cfg)[:3]
        self.ids = [r.run.run_id for r in self.rows]
        self.logged: list[dict] = []
        self.output: list[str] = []

    def run(self, plan: dict[str, list[str]] | None = None, rows=None, timeout_s: float = 30,
            sha: str = "abc123") -> list[str]:
        self.monkeypatch.setenv("FAKE_CHILD_PLAN", json.dumps(plan or {}))
        ctx = Context(cfg=self.cfg, mode=self.mode, git_sha=sha,
                      child_cmd=[sys.executable, str(FAKE_CHILD)], timeout_s=timeout_s,
                      max_retries=2, mlflow_logger=self.logged.append, out=self.output.append)
        return run_rows(ctx, rows if rows is not None else self.rows)

    def calls(self) -> list[tuple[str, int, str]]:
        if not self.calls_file.exists():
            return []
        return [(a, int(b), c) for a, b, c in (ln.split() for ln in self.calls_file.read_text().splitlines())]

    def results(self) -> list[dict[str, str]]:
        return read(self.mode.results_csv)

    def failures(self) -> list[dict[str, str]]:
        return read(self.mode.failures_csv)


def read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def h(tmp_path, monkeypatch) -> Harness:
    return Harness(tmp_path, monkeypatch)


def test_all_runs_succeed(h: Harness) -> None:
    assert h.run() == []
    rows = h.results()
    assert [r["run_id"] for r in rows] == h.ids
    with h.mode.results_csv.open() as f:
        assert next(csv.reader(f)) == RESULT_COLUMNS
    assert all(r["status"] == "ok" and r["attempt"] == "1" and r["git_sha"] == "abc123" for r in rows)
    assert all((h.mode.runs_dir / i / "adapter" / "adapter_model.safetensors").exists() for i in h.ids)
    assert not h.mode.failures_csv.exists()
    assert [p["run_name"] for p in h.logged] == h.ids
    assert "All 3 run(s) complete" in h.output[-1]


def test_resume_skips_finished_runs(h: Harness) -> None:
    h.run(rows=h.rows[:2])
    h.calls_file.unlink()
    assert h.run() == []
    assert h.calls() == [(h.ids[2], 1, "ok")]                 # only the unfinished run started
    assert [r["run_id"] for r in h.results()] == h.ids
    assert any("Resume: 2 run(s)" in line for line in h.output)


def test_crash_is_logged_and_retried(h: Harness) -> None:
    assert h.run({h.ids[1]: ["crash", "ok"]}) == []
    (fail,) = h.failures()
    assert list(fail) == FAILURE_COLUMNS
    assert (fail["run_id"], fail["attempt"], fail["status"], fail["exit_code"]) == (h.ids[1], "1", "crash", "3")
    assert "out of memory" in fail["message"]
    ok = {r["run_id"]: r for r in h.results()}
    assert ok[h.ids[1]]["attempt"] == "2"
    # retried after the first pass over all runs
    assert [c[0] for c in h.calls()] == [h.ids[0], h.ids[1], h.ids[2], h.ids[1]]


def test_persistent_failure_warns_after_two_retries(h: Harness) -> None:
    missing = h.run({h.ids[0]: ["crash"]})
    assert missing == [h.ids[0]]
    assert [c for c in h.calls() if c[0] == h.ids[0]] == [(h.ids[0], a, "crash") for a in (1, 2, 3)]
    assert [f["attempt"] for f in h.failures()] == ["1", "2", "3"]
    assert h.ids[0] not in {r["run_id"] for r in h.results()}
    assert h.ids[0] not in {p["run_name"] for p in h.logged}
    warning = "\n".join(h.output)
    assert "MISSING" in warning and h.ids[0] in warning
    # a later invocation continues the attempt numbering and can still complete the run
    h.calls_file.unlink()
    assert h.run() == []
    assert h.calls() == [(h.ids[0], 4, "ok")]


def test_timeout_is_handled(h: Harness) -> None:
    assert h.run({h.ids[0]: ["sleep", "ok"]}, rows=h.rows[:1], timeout_s=5) == []
    (fail,) = h.failures()
    assert fail["status"] == "timeout" and fail["exit_code"] == ""
    assert h.results()[0]["attempt"] == "2"


def test_diverged_run_is_a_result_not_a_failure(h: Harness) -> None:
    assert h.run({h.ids[0]: ["diverged"]}, rows=h.rows[:1]) == []
    assert h.calls() == [(h.ids[0], 1, "diverged")]           # not retried
    assert not h.mode.failures_csv.exists()
    (row,) = h.results()
    assert row["diverged"] == "True" and row["val_loss"] == "nan"
    assert float(row["chrf_en_fr"]) == 0.0 and float(row["bleu_fr_en"]) == 0.0
    assert float(row["chrf_en_es"]) == 100.0                  # directions that worked are scored
    assert (h.mode.runs_dir / h.ids[0] / "adapter").exists()
    assert h.logged[0]["tags"]["diverged"] == "True"


def test_exit_0_without_metrics_is_a_failure(h: Harness) -> None:
    h.run({h.ids[0]: ["no_metrics", "ok"]}, rows=h.rows[:1])
    assert h.failures()[0]["status"] == "no_metrics"


def test_adapter_only_saved_after_successful_evaluation(h: Harness) -> None:
    h.run({h.ids[0]: ["eval_crash"]}, rows=h.rows[:1])
    assert {f["status"] for f in h.failures()} == {"crash"}
    assert not (h.mode.runs_dir / h.ids[0] / "adapter").exists()


def test_metrics_json_matches_results_schema(h: Harness) -> None:
    h.run(rows=h.rows[:1])
    metrics = json.loads((h.mode.runs_dir / h.ids[0] / "attempt1" / "metrics.json").read_text())
    assert set(METRIC_COLUMNS) <= set(metrics)
    (row,) = h.results()
    assert list(row) == RESULT_COLUMNS
    for c in METRIC_COLUMNS:
        assert row[c] == ("" if metrics[c] is None else str(metrics[c]))   # csv writes None as ""
    assert row["total_steps"] == "10" and row["n_train_examples"] == "12800"
    assert float(row["copy_rate_es_en"]) == 1.0 and float(row["copy_rate_en_es"]) == 0.0


def test_mixed_code_versions_refused(h: Harness) -> None:
    h.run(rows=h.rows[:1], sha="old")
    with pytest.raises(SystemExit, match="Never mix code versions"):
        h.run(sha="new")


def test_mlflow_payload(h: Harness) -> None:
    h.run(rows=h.rows[:1])
    p = h.logged[0]
    assert p["experiment"] == "m2-doe"
    r = h.rows[0].run
    tags = p["tags"]
    assert (tags["run_id"], tags["batch"], tags["block"], tags["git_sha"]) == (
        r.run_id, str(r.effective_batch), str(r.block), "abc123")
    assert "version.torch" in tags and "version.transformers" in tags
    assert p["params"]["fixed.lora_rank"] == 16
    assert all(math.isfinite(v) for v in p["metrics"].values())
    assert [s for s, _ in p["step_metrics"]] == [5, 10]


def test_payload_drops_non_finite_metrics(h: Harness) -> None:
    h.run({h.ids[0]: ["diverged"]}, rows=h.rows[:1])
    assert "val_loss" not in h.logged[0]["metrics"]
    assert h.logged[0]["metrics"]["diverged"] == 1.0


def test_csv_schema_drift_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    append_csv(path, {"a": 1}, ["a"])
    with pytest.raises(ValueError, match="columns differ"):
        append_csv(path, {"a": 1, "b": 2}, ["a", "b"])



def test_timeout_defaults_to_config(h: Harness) -> None:
    ctx = Context(cfg=h.cfg, mode=h.mode, git_sha="abc123")
    assert ctx.timeout_seconds == h.cfg.timeout_min * 60 == 120 * 60
    assert Context(cfg=h.cfg, mode=h.mode, git_sha="abc123", timeout_s=5).timeout_seconds == 5


def test_swap_columns_reach_results_csv(h: Harness) -> None:
    assert h.run(rows=h.rows[:1]) == []
    row = h.results()[0]
    assert {"swap_start_mb", "swap_end_mb"} <= set(row)
