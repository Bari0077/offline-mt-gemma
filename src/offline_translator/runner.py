"""DoE parent: orchestrates one child process per run, resume, failures, retries, MLflow.

The parent never imports torch and never loads a model. It appends a results row and an MLflow
run only when the child exited with code 0 and wrote its metrics file.
"""
from __future__ import annotations

import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from offline_translator.doe import (FAILURE_COLUMNS, METRIC_COLUMNS, RESULT_COLUMNS, DesignRow,
                                    DoeConfig, results_row)
from offline_translator.runspec import ChildSpec

CHILD_CMD = [sys.executable, "-m", "offline_translator.doe_child"]
MAX_RETRIES = 2
SOURCE_PATHS = ["src", "scripts", "configs", "pyproject.toml", "uv.lock"]   # code-freeze check


@dataclass(frozen=True)
class Mode:
    name: str                       # "doe" | "smoke" | "dry_run"
    results_csv: Path
    failures_csv: Path
    runs_dir: Path
    experiment: str                 # MLflow experiment
    max_steps: int = -1
    logging_steps: int = 25
    dev_limit: int | None = None
    val_limit: int | None = None


def make_mode(name: str, cfg: DoeConfig) -> Mode:
    results = Path(cfg.design_csv).parent                       # results/doe
    if name == "doe":
        return Mode("doe", results / "results.csv", results / "failures.csv", Path("runs/doe"), "m2-doe")
    if name == "smoke":
        return Mode("smoke", results / "smoke.csv", results / "smoke_failures.csv",
                    Path("runs/doe_smoke"), "m2-doe-smoke")
    if name == "dry_run":
        return Mode("dry_run", results / "dry_run.csv", results / "dry_run_failures.csv",
                    Path("runs/doe_dry_run"), "m2-doe-dry-run",
                    max_steps=20, logging_steps=5, dev_limit=50, val_limit=100)
    raise ValueError(f"unknown mode {name}")


# --------------------------------------------------------------------------- CSV helpers
def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_csv(path: Path, row: dict[str, Any], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != columns:
            raise ValueError(f"{path}: columns differ from the current schema; move the file away")
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def completed_run_ids(results_csv: Path) -> set[str]:
    return {r["run_id"] for r in read_csv(results_csv) if r.get("status") == "ok"}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- git
def git_sha(repo: Path = Path(".")) -> str:
    """HEAD commit; `-dirty` if source files (not results) have uncommitted changes."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--",
                                *SOURCE_PATHS], cwd=repo, capture_output=True, text=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


# --------------------------------------------------------------------------- one child
@dataclass
class Attempt:
    status: str                     # ok | crash | timeout | no_metrics
    exit_code: int | None
    seconds: float
    started_at: str
    finished_at: str
    log_file: Path
    metrics: dict[str, Any] | None = None


def launch_child(cmd: list[str], spec_path: Path, log_path: Path, timeout_s: float) -> tuple[int | None, bool]:
    """Run the child with output to `log_path`. Returns (exit code, timed out)."""
    with log_path.open("ab") as log:
        proc = subprocess.Popen([*cmd, str(spec_path)], stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)       # own process group: kill it as a whole
        try:
            return proc.wait(timeout=timeout_s), False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return None, True
        except BaseException:          # Ctrl-C in tmux: do not leave an orphaned training process
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise


def last_line(path: Path, limit: int = 300) -> str:
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ""
    return lines[-1][:limit] if lines else ""


@dataclass
class Context:
    cfg: DoeConfig
    mode: Mode
    git_sha: str
    child_cmd: list[str] = field(default_factory=lambda: list(CHILD_CMD))
    timeout_s: float | None = None          # None = runner.timeout_min from configs/doe.yaml
    max_retries: int = MAX_RETRIES
    mlflow_logger: Callable[[dict[str, Any]], None] | None = None
    out: Callable[[str], None] = print

    @property
    def timeout_seconds(self) -> float:
        return self.timeout_s if self.timeout_s is not None else self.cfg.timeout_min * 60


def next_attempt(ctx: Context, run_id: str) -> int:
    return 1 + sum(1 for r in read_csv(ctx.mode.failures_csv) if r["run_id"] == run_id)


def run_attempt(ctx: Context, row: DesignRow, attempt: int) -> Attempt:
    r = row.run
    run_dir = ctx.mode.runs_dir / r.run_id
    attempt_dir = run_dir / f"attempt{attempt}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = attempt_dir / "metrics.json"
    metrics_path.unlink(missing_ok=True)
    spec = ChildSpec(
        run_id=r.run_id, mode=ctx.mode.name, attempt=attempt, lr=r.lr,
        effective_batch=r.effective_batch, seed=r.seed, block=r.block,
        n_train_examples=r.n_train_examples, train_file=ctx.cfg.train_file,
        validation=ctx.cfg.validation, attempt_dir=str(attempt_dir),
        adapter_dir=str(run_dir / "adapter"), metrics_path=str(metrics_path),
        spawned_at=time.time(), max_steps=ctx.mode.max_steps, logging_steps=ctx.mode.logging_steps,
        dev_limit=ctx.mode.dev_limit, val_limit=ctx.mode.val_limit)
    spec_path = attempt_dir / "spec.json"
    spec.save(spec_path)
    log_path = attempt_dir / "child.log"

    started, t0 = now_iso(), time.time()
    code, timed_out = launch_child(ctx.child_cmd, spec_path, log_path, ctx.timeout_seconds)
    seconds, finished = time.time() - t0, now_iso()
    if timed_out:
        return Attempt("timeout", None, seconds, started, finished, log_path)
    if code != 0:
        return Attempt("crash", code, seconds, started, finished, log_path)
    if not metrics_path.exists():
        return Attempt("no_metrics", code, seconds, started, finished, log_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return Attempt("ok", code, seconds, started, finished, log_path, metrics)


def mlflow_payload(row: dict[str, Any], metrics: dict[str, Any], mode: Mode,
                   cfg: DoeConfig) -> dict[str, Any]:
    tags = {"run_id": row["run_id"], "lr": row["lr"], "batch": str(row["effective_batch"]),
            "block": str(row["block"]), "seed": str(row["seed"]), "git_sha": row["git_sha"],
            "mode": mode.name, "diverged": str(row["diverged"]),
            "base_model_revision": str(metrics.get("base_model_revision")),
            "chrf_signature": metrics["chrf_signature"], "bleu_signature": metrics["bleu_signature"],
            **{f"version.{k}": v for k, v in metrics.get("package_versions", {}).items()}}
    params = {"lr": row["lr"], "effective_batch": row["effective_batch"],
              "grad_accum": row["grad_accum"], "block": row["block"], "seed": row["seed"],
              "n_train_examples": row["n_train_examples"], "total_steps": row["total_steps"],
              "attempt": row["attempt"], **{f"optimizer.{k}": v for k, v in metrics.get("optimizer", {}).items()},
              **{f"fixed.{k}": v for k, v in cfg.fixed.items()}}
    numeric = {c: float(row[c]) for c in METRIC_COLUMNS if c != "diverged"
               and isinstance(row[c], (int, float)) and math.isfinite(row[c])}
    numeric["diverged"] = float(bool(row["diverged"]))
    steps = []
    for h in metrics.get("log_history", []):
        values = {k: float(h[k]) for k in ("loss", "grad_norm", "learning_rate")
                  if isinstance(h.get(k), (int, float)) and math.isfinite(h[k])}
        if values and "step" in h:
            steps.append((int(h["step"]), {f"train_{k}" if k == "loss" else k: v for k, v in values.items()}))
    return {"experiment": mode.experiment, "run_name": row["run_id"], "tags": tags, "params": params,
            "metrics": numeric, "step_metrics": steps}


def log_to_mlflow(payload: dict[str, Any]) -> None:
    import mlflow    # imported lazily: slow, and not needed by tests

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(payload["experiment"])
    with mlflow.start_run(run_name=payload["run_name"]):
        mlflow.set_tags(payload["tags"])
        mlflow.log_params(payload["params"])
        mlflow.log_metrics(payload["metrics"])
        for step, values in payload["step_metrics"]:
            mlflow.log_metrics(values, step=step)


def try_run(ctx: Context, row: DesignRow) -> bool:
    """One attempt of one run. True if it produced a results row."""
    run_id = row.run.run_id
    attempt = next_attempt(ctx, run_id)
    ctx.out(f"[{now_iso()}] START {run_id} (attempt {attempt}, global_order {row.global_order})")
    a = run_attempt(ctx, row, attempt)
    if a.status != "ok":
        append_csv(ctx.mode.failures_csv, {
            "run_id": run_id, "attempt": attempt, "status": a.status, "exit_code": a.exit_code,
            "seconds": round(a.seconds, 1), "started_at": a.started_at, "finished_at": a.finished_at,
            "log_file": str(a.log_file), "message": last_line(a.log_file)}, FAILURE_COLUMNS)
        ctx.out(f"[{now_iso()}] FAILED {run_id}: {a.status} after {a.seconds / 60:.1f} min "
                f"(log: {a.log_file})")
        return False

    assert a.metrics is not None
    result = results_row(row, a.metrics, attempt, a.started_at, a.finished_at, ctx.git_sha)
    append_csv(ctx.mode.results_csv, result, RESULT_COLUMNS)
    flag = "  DIVERGED (valid result)" if result["diverged"] else ""
    ctx.out(f"[{now_iso()}] OK {run_id}: chrf_mean={result['chrf_mean']} val_loss={result['val_loss']} "
            f"{a.seconds / 60:.1f} min{flag}")
    if ctx.mlflow_logger is not None:
        try:
            ctx.mlflow_logger(mlflow_payload(result, a.metrics, ctx.mode, ctx.cfg))
        except Exception as exc:  # noqa: BLE001 - results.csv is the source of truth
            ctx.out(f"WARNING: MLflow logging failed for {run_id}: {exc!r} (results.csv row written)")
    return True


def check_code_version(ctx: Context) -> None:
    """Never mix code versions inside one experiment (docs/M2_PLAN.md, code freeze)."""
    shas = {r["git_sha"] for r in read_csv(ctx.mode.results_csv) if r.get("status") == "ok"}
    if shas and shas != {ctx.git_sha}:
        raise SystemExit(f"{ctx.mode.results_csv} has runs from git {sorted(shas)}, current code is "
                         f"{ctx.git_sha}. Never mix code versions: re-run affected runs into a new file.")


def run_rows(ctx: Context, rows: list[DesignRow]) -> list[str]:
    """Run every row not yet in the results file; retry failures; return run_ids still missing."""
    if ctx.mode.name == "doe":
        check_code_version(ctx)
    done = completed_run_ids(ctx.mode.results_csv)
    skipped = [r.run.run_id for r in rows if r.run.run_id in done]
    if skipped:
        ctx.out(f"Resume: {len(skipped)} run(s) already in {ctx.mode.results_csv}, skipped.")
    failed = [r for r in sorted(rows, key=lambda r: r.global_order) if r.run.run_id not in done]
    failed = [r for r in failed if not try_run(ctx, r)]
    for retry in range(1, ctx.max_retries + 1):
        if not failed:
            break
        ctx.out(f"Retry round {retry}/{ctx.max_retries}: {[r.run.run_id for r in failed]}")
        failed = [r for r in failed if not try_run(ctx, r)]

    done = completed_run_ids(ctx.mode.results_csv)
    missing = [r.run.run_id for r in rows if r.run.run_id not in done]
    if missing:
        bar = "!" * 78
        ctx.out("\n".join([bar, f"WARNING: {len(missing)} of {len(rows)} run(s) still MISSING after "
                           f"{ctx.max_retries} retries:", *[f"  - {m}" for m in missing],
                           f"See {ctx.mode.failures_csv} and the child logs. The design needs every run; "
                           "re-run this command to try again.", bar]))
    else:
        ctx.out(f"All {len(rows)} run(s) complete in {ctx.mode.results_csv}.")
    return missing

