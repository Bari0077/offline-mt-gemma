"""Stage F: learning curve with the DoE-selected combination (config, run rows, estimates, checks).

The runs reuse the DoE parent/child machinery unchanged (`runner.py`, `doe_child.py`): one child
process per run, same training and full FLORES+ dev evaluation, same results schema.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from offline_translator.config import RunConfig
from offline_translator.doe import DesignRow, DoeConfig, format_lr, load_doe_config, size_basis
from offline_translator.final_subset import check_sizes, train_file
from offline_translator.runner import Mode, read_csv


@dataclass(frozen=True)
class FinalConfig:
    doe_config: str
    lr: float
    effective_batch: int
    seed: int
    sizes: tuple[int, ...]
    timeout_factor: float
    min_timeout_min: float
    source: str
    validation: str
    subset_seed: int
    train_dir: str
    sha256_file: str
    filter_counts: str
    results_csv: str
    failures_csv: str
    runs_dir: str
    experiment: str
    baselines: str
    fallback_csv: str
    figure: str

    def __post_init__(self) -> None:
        check_sizes(self.sizes)
        for n in self.sizes:            # also validates the batch (multiple of the per-device batch)
            RunConfig("check", self.lr, self.effective_batch, self.seed, 0, n)
        if self.timeout_factor < 1 or self.min_timeout_min <= 0:
            raise ValueError("timeout_factor must be >= 1 and min_timeout_min positive")

    def train_file(self, n: int) -> Path:
        return train_file(self.train_dir, n)

    def mode(self) -> Mode:
        return Mode("final", Path(self.results_csv), Path(self.failures_csv), Path(self.runs_dir),
                    self.experiment)


def load_final_config(path: str | Path = "configs/final.yaml") -> FinalConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    run, data, out, rep = raw["run"], raw["data"], raw["output"], raw["report"]
    if not isinstance(run["lr"], (int, float)):
        raise ValueError(f"run.lr must be a number (write 3.0e-4, not 3e-4): {run['lr']!r}")
    return FinalConfig(
        doe_config=raw["doe_config"], lr=float(run["lr"]), effective_batch=int(run["effective_batch"]),
        seed=int(run["seed"]), sizes=tuple(int(n) for n in run["sizes"]),
        timeout_factor=float(run["timeout_factor"]), min_timeout_min=float(run["min_timeout_min"]),
        source=data["source"], validation=data["validation"], subset_seed=int(data["subset_seed"]),
        train_dir=data["train_dir"], sha256_file=data["sha256_file"], filter_counts=data["filter_counts"],
        results_csv=out["results_csv"], failures_csv=out["failures_csv"], runs_dir=out["runs_dir"],
        experiment=out["experiment"], baselines=rep["baselines"], fallback_csv=rep["fallback_csv"],
        figure=rep["figure"])


def final_run_id(n: int, lr: float, effective_batch: int, seed: int) -> str:
    return f"final_n{n}_lr{format_lr(lr)}_bs{effective_batch}_s{seed}"


def final_rows(cfg: FinalConfig) -> list[DesignRow]:
    """One row per size, smallest first (block 0: not part of the DoE design)."""
    rows = []
    for i, n in enumerate(cfg.sizes, start=1):
        run = RunConfig(final_run_id(n, cfg.lr, cfg.effective_batch, cfg.seed), cfg.lr,
                        cfg.effective_batch, cfg.seed, block=0, n_train_examples=n)
        rows.append(DesignRow(run, order_in_block=i, global_order=i))
    return rows


def run_doe_config(doe: DoeConfig, cfg: FinalConfig, n: int) -> DoeConfig:
    """The DoE config with this run's training file and the validation set (as the runner reads them)."""
    return replace(doe, train_file=str(cfg.train_file(n)), validation=cfg.validation)


def load_doe(cfg: FinalConfig) -> DoeConfig:
    return load_doe_config(cfg.doe_config)


# --------------------------------------------------------------------------- estimate and timeout
@dataclass(frozen=True)
class RunEstimate:
    run_id: str
    n_train_examples: int
    total_steps: int
    warmup_steps: int
    minutes: float
    timeout_min: float


def doe_rows_for(doe_results: list[dict[str, str]], lr: float, effective_batch: int) -> list[dict[str, str]]:
    """Successful DoE rows of the chosen combination."""
    return [r for r in doe_results if r.get("status") == "ok" and float(r["lr"]) == lr
            and int(r["effective_batch"]) == effective_batch]


def estimate_runs(cfg: FinalConfig, doe_results: list[dict[str, str]]) -> tuple[list[RunEstimate], str]:
    """Time per run from the slowest DoE run of the same combination (`doe.size_basis`)."""
    rows = doe_rows_for(doe_results, cfg.lr, cfg.effective_batch)
    if not rows:
        raise ValueError(f"no successful DoE run with lr={format_lr(cfg.lr)} batch={cfg.effective_batch}")
    basis = size_basis(rows)
    out = []
    for row in final_rows(cfg):
        r = row.run
        minutes = (basis.load_seconds + basis.eval_seconds + basis.seconds_per_example * r.n_train_examples) / 60
        timeout = max(cfg.min_timeout_min, math.ceil(cfg.timeout_factor * minutes))
        out.append(RunEstimate(r.run_id, r.n_train_examples, r.total_steps, r.warmup_steps, minutes, timeout))
    note = (f"basis: {basis.seconds_per_example:.4f} s per example (slowest DoE run {basis.slowest_run}, "
            f"of {len(rows)}), load {basis.load_seconds:.0f} s, val loss + dev eval {basis.eval_seconds:.0f} s")
    return out, note


def format_estimates(estimates: list[RunEstimate], note: str) -> str:
    lines = [note, "",
             f"{'run_id':<34} {'examples':>9} {'steps':>6} {'warm-up':>8} {'est. min':>9} {'timeout':>8}"]
    for e in estimates:
        lines.append(f"{e.run_id:<34} {e.n_train_examples:>9,} {e.total_steps:>6} {e.warmup_steps:>8} "
                     f"{e.minutes:>9.1f} {e.timeout_min:>8g}")
    total = sum(e.minutes for e in estimates)
    lines.append(f"{'total':<34} {'':>9} {'':>6} {'':>8} {total:>9.1f}  (= {total / 60:.1f} h)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- pre-flight
def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sha_file(path: Path) -> dict[str, str]:
    """`shasum -a 256 -c` format: `<sha>  <path>` per line -> {path: sha}."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, name = line.split(maxsplit=1)
            out[name.strip()] = sha
    return out


def check_subsets(cfg: FinalConfig) -> dict[int, str]:
    """Every subset file exists, matches its recorded sha256 and has n lines. Returns {n: sha}."""
    sha_file = Path(cfg.sha256_file)
    if not sha_file.exists():
        raise SystemExit(f"missing {sha_file}: run scripts/make_final_subsets.py first")
    recorded = read_sha_file(sha_file)
    out = {}
    for n in cfg.sizes:
        path = cfg.train_file(n)
        if not path.exists():
            raise SystemExit(f"missing {path}: run scripts/make_final_subsets.py first")
        if str(path) not in recorded:
            raise SystemExit(f"{path} is not listed in {sha_file}: re-run scripts/make_final_subsets.py")
        actual = sha256_path(path)
        if actual != recorded[str(path)]:
            raise SystemExit(f"{path} sha256 {actual} does not match {sha_file} ({recorded[str(path)]})")
        with path.open("rb") as f:
            lines = sum(1 for _ in f)
        if lines != n:
            raise SystemExit(f"{path} has {lines} lines, expected {n}")
        out[n] = actual
    return out


def check_clean(sha: str) -> None:
    if sha == "unknown":
        raise SystemExit("cannot read the git commit: run from the repository")
    if sha.endswith("-dirty"):
        raise SystemExit("uncommitted changes in src/, scripts/, configs/, pyproject.toml or uv.lock: "
                         "commit (and tag) first")


def doe_results_path(doe: DoeConfig) -> Path:
    return Path(doe.design_csv).parent / "results.csv"


def load_doe_results(doe: DoeConfig) -> list[dict[str, Any]]:
    return read_csv(doe_results_path(doe))
