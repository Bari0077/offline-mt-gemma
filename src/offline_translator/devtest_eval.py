"""FLORES+ devtest evaluation: the ONLY module allowed to load FLORES+ devtest (see docs/M2_PLAN.md).

Devtest is for reporting only, never for decisions (devtest protocol). Every invocation of
`scripts/eval_devtest.py` is logged in `results/devtest/eval_log.csv`; scores are appended to
`results/devtest/devtest_scores.csv` (long format). Per-sentence outputs stay local in
`results/devtest/hyps/` (gitignored, FLORES+ licence).

Statistics (sacreBLEU 2.6.0, seed 12345, 1,000 resamples):
- chrF++ / BLEU per direction: `corpus_score(n_bootstrap=1000)` (sacreBLEU's 95 % CI).
- The mean over the 4 directions, copy rate and subgroups use the same resampling as sacreBLEU
  (`default_rng(12345).choice(n, (1000, n))`). All directions share the same sentence ids, so one
  resample selects the same sentences in every direction; the mean is computed per resample.
- Paired bootstrap tests (adapter vs zero-shot and vs Marian): sacreBLEU `PairedTest` per direction;
  for the mean, the same procedure (`_paired_bs_test`) applied to the per-resample means.
- CI: sacreBLEU's `estimate_ci` (bootstrap mean, half-width of the 2.5-97.5 % range); the bounds
  are stored as well.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest

from offline_translator.common import DIRECTIONS, FLORES_CODES, MODEL_ID, normalize
from offline_translator.data import FLORES_REPO, FLORES_REVISION
from offline_translator.evaluation import DIRECTION_KEYS, EVAL_BATCH_SIZE, MAX_NEW_TOKENS

FLORES_DEVTEST_SIZE = 1012           # sentences per language (dev has 997)
SEED = 12345                         # sacreBLEU's default SACREBLEU_SEED
N_RESAMPLES = 1000
SYSTEMS = ("zeroshot", "marian", "adapter")
BASELINES = ("zeroshot", "marian")
LENGTH_GROUPS = ("short", "medium", "long")
ADAPTER_WEIGHTS = "adapter_model.safetensors"
OUT_DIR = Path("results/devtest")

SCORE_COLUMNS = ["eval_id", "system", "system_key", "adapter_sha256", "git_sha", "group_type", "group",
                 "direction", "metric", "n", "score", "bs_mean", "ci_half", "ci_low", "ci_high",
                 "comparison", "baseline_eval_id", "baseline_score", "delta", "p_value"]
LOG_COLUMNS = ["eval_id", "started_at", "finished_at", "status", "message", "system", "system_key",
               "adapter_path", "adapter_sha256", "force", "git_sha", "flores_revision",
               "base_model_revision", "n_per_direction", "seed", "n_resamples", "length_cut_points",
               "length_group_sizes", "domain_group_sizes", "chrf_signature", "bleu_signature",
               "sacrebleu_version", "hyps_dir", "hyps_sha256", "baseline_eval_ids"]


# --------------------------------------------------------------------------- data
@dataclass(frozen=True)
class DevtestSet:
    ids: list[int]
    texts: dict[str, list[str]]      # lang -> sentences, aligned by id
    domains: list[str]               # per id (identical in every language)


def devtest_file(lang: str) -> str:
    return f"devtest/{FLORES_CODES[lang]}.jsonl"


def load_devtest_rows(lang: str) -> list[tuple[int, str, str]]:
    """(id, text, domain) of one language's FLORES+ devtest file, sorted by id."""
    from datasets import load_dataset

    ds = load_dataset(FLORES_REPO, data_files={"devtest": devtest_file(lang)}, split="devtest",
                      revision=FLORES_REVISION).sort("id")
    return list(zip(ds["id"], ds["text"], ds["domain"]))


def build_devtest_set(rows: dict[str, list[tuple[int, str, str]]],
                      expected_size: int = FLORES_DEVTEST_SIZE) -> DevtestSet:
    """Checks: `expected_size` (1,012) rows per language, unique aligned ids, same domain per id."""
    reference: list[tuple[int, str]] | None = None
    for lang, lang_rows in rows.items():
        if len(lang_rows) != expected_size:
            raise ValueError(f"FLORES+ devtest {lang}: {len(lang_rows)} sentences, expected {expected_size}")
        ids = [i for i, _, _ in lang_rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"FLORES+ devtest {lang}: duplicate ids")
        keyed = [(i, d) for i, _, d in lang_rows]
        if reference is None:
            reference = keyed
        elif [i for i, _ in keyed] != [i for i, _ in reference]:
            raise ValueError(f"FLORES+ devtest {lang}: ids not aligned")
        elif keyed != reference:
            raise ValueError(f"FLORES+ devtest {lang}: domains differ from the first language")
    assert reference is not None
    return DevtestSet(ids=[i for i, _ in reference],
                      texts={lang: [t for _, t, _ in r] for lang, r in rows.items()},
                      domains=[d for _, d in reference])


def load_devtest_set(load_rows: Callable[[str], list[tuple[int, str, str]]] = load_devtest_rows,
                     langs: Sequence[str] = ("en", "es", "fr")) -> DevtestSet:
    return build_devtest_set({lang: load_rows(lang) for lang in langs})


# --------------------------------------------------------------------------- groups
@dataclass(frozen=True)
class LengthThirds:
    cut_points: tuple[float, float]  # 1/3 and 2/3 quantiles (numpy linear) of English lengths (chars)
    groups: list[str]                # per id: short (<= q1) | medium (<= q2) | long


def length_thirds(english: list[str]) -> LengthThirds:
    lengths = np.array([len(t) for t in english], dtype=float)
    q1, q2 = (float(q) for q in np.quantile(lengths, [1 / 3, 2 / 3]))
    groups = [LENGTH_GROUPS[0] if n <= q1 else LENGTH_GROUPS[1] if n <= q2 else LENGTH_GROUPS[2]
              for n in lengths]
    return LengthThirds((q1, q2), groups)


def group_positions(labels: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, label in enumerate(labels):
        out.setdefault(label, []).append(i)
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------- bootstrap
def ensure_seed() -> None:
    """sacreBLEU reads its bootstrap seed from SACREBLEU_SEED; it must be ours."""
    current = os.environ.setdefault("SACREBLEU_SEED", str(SEED))
    if current != str(SEED):
        raise RuntimeError(f"SACREBLEU_SEED={current}, expected {SEED}: unset it")


def resample_indices(n: int, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> np.ndarray:
    """Exactly sacreBLEU's bootstrap draw (`_bootstrap_resample` / `_paired_bs_test`)."""
    return np.random.default_rng(seed).choice(n, size=(n_resamples, n), replace=True)


@dataclass(frozen=True)
class CI:
    bs_mean: float
    ci_half: float
    ci_low: float
    ci_high: float


def estimate_ci(samples: np.ndarray) -> CI:
    """sacreBLEU's `estimate_ci` (mean, half-width), plus the bounds it uses."""
    s = np.sort(np.asarray(samples, dtype=float))
    lo = len(s) // 40
    low, high = float(s[lo]), float(s[len(s) - lo - 1])
    return CI(float(s.mean()), 0.5 * (high - low), low, high)


def make_metric(name: str) -> CHRF | BLEU:
    return CHRF(word_order=2) if name == "chrf" else BLEU()


def metric_samples(name: str, hyps: list[str], refs: list[str], idxs: np.ndarray) -> tuple[float, np.ndarray]:
    """Corpus score and the score of every resample (sacreBLEU's sufficient statistics, float32)."""
    if name == "copy_rate":
        copies = np.array([normalize(h) == normalize(r) for h, r in zip(hyps, refs)], dtype=float)
        return float(copies.mean()), copies[idxs].mean(axis=1)
    metric = make_metric(name)
    stats = metric._extract_corpus_statistics(hyps, [refs])
    score = metric._aggregate_and_compute(stats).score
    stats_np = np.array(stats, dtype="float32")
    return score, np.array([metric._compute_score_from_stats(s.sum(0)).score for s in stats_np[idxs]])


def paired_p_value(sys_score: float, bl_score: float, sys_samples: np.ndarray, bl_samples: np.ndarray) -> float:
    """sacreBLEU `_paired_bs_test` on given resample scores (same indices for both systems)."""
    diff = abs(bl_score - sys_score)
    sample_diffs = np.abs(sys_samples - bl_samples)
    stats = sample_diffs - sample_diffs.mean()
    return (int(np.sum(stats > diff)) + 1) / (len(stats) + 1)


def sacrebleu_paired(bl_hyps: list[str], sys_hyps: list[str], refs: list[str]) -> dict[str, float]:
    """Per-direction p-values from sacreBLEU's PairedTest (bootstrap, 1,000 resamples)."""
    ensure_seed()
    _, res = PairedTest([("baseline", bl_hyps), ("system", sys_hyps)],
                        {"chrf": CHRF(word_order=2), "bleu": BLEU()}, [refs],
                        test_type="bs", n_samples=N_RESAMPLES)()
    names = [k for k in res if k != "System"]          # sacreBLEU renames: chrF2++, BLEU
    return {"chrf": float(res[names[0]][1].p_value), "bleu": float(res[names[1]][1].p_value)}


# --------------------------------------------------------------------------- scoring
Hyps = dict[str, list[str]]          # direction key (en_es ...) -> outputs, aligned with the ids


@dataclass
class Scored:
    rows: list[dict[str, Any]] = field(default_factory=list)
    samples: dict[tuple[str, str], tuple[float, np.ndarray]] = field(default_factory=dict)


def direction_texts(data: DevtestSet) -> dict[str, tuple[list[str], list[str]]]:
    return {k: (data.texts[s], data.texts[t]) for (s, t), k in zip(DIRECTIONS, DIRECTION_KEYS)}


def _row(group_type: str, group: str, direction: str, metric: str, n: int, score: float,
         ci: CI | None = None, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"group_type": group_type, "group": group, "direction": direction,
                           "metric": metric, "n": n, "score": round(score, 4), "comparison": "none"}
    if ci is not None:
        row.update(bs_mean=round(ci.bs_mean, 4), ci_half=round(ci.ci_half, 4),
                   ci_low=round(ci.ci_low, 4), ci_high=round(ci.ci_high, 4))
    row.update(extra)
    return row


def score_group(hyps: Hyps, data: DevtestSet, positions: list[int], group_type: str, group: str,
                metrics: Sequence[str]) -> Scored:
    """Scores with CI per direction and for the mean over the 4 directions, on the given ids."""
    out = Scored()
    texts = direction_texts(data)
    idxs = resample_indices(len(positions))
    for metric in metrics:
        per_dir = []
        for key in DIRECTION_KEYS:
            srcs, refs = texts[key]
            h = [hyps[key][i] for i in positions]
            other = [srcs[i] for i in positions] if metric == "copy_rate" else [refs[i] for i in positions]
            score, samples = metric_samples(metric, h, other, idxs)
            per_dir.append((score, samples))
            out.samples[(key, metric)] = (score, samples)
            out.rows.append(_row(group_type, group, key, metric, len(positions), score, estimate_ci(samples)))
        mean_score = float(np.mean([s for s, _ in per_dir]))
        mean_samples = np.mean([smp for _, smp in per_dir], axis=0)
        out.samples[("mean", metric)] = (mean_score, mean_samples)
        out.rows.append(_row(group_type, group, "mean", metric, len(positions), mean_score,
                             estimate_ci(mean_samples)))
    return out


def check_sacrebleu_ci(hyps: Hyps, data: DevtestSet, scored: Scored) -> tuple[str, str]:
    """Per-direction chrF++/BLEU must equal sacreBLEU's own `corpus_score(n_bootstrap=1000)`.

    Returns the chrF++ and BLEU signatures (with bs:1000 and seed:12345)."""
    ensure_seed()
    sigs = {}
    texts = direction_texts(data)
    for key in DIRECTION_KEYS:
        refs = texts[key][1]
        for name in ("chrf", "bleu"):
            metric = make_metric(name)
            s = metric.corpus_score(hyps[key], [refs], n_bootstrap=N_RESAMPLES)
            ours = estimate_ci(scored.samples[(key, name)][1])
            if not (math.isclose(s.score, scored.samples[(key, name)][0], abs_tol=1e-6)
                    and math.isclose(float(s._mean), ours.bs_mean, abs_tol=1e-3)
                    and math.isclose(float(s._ci), ours.ci_half, abs_tol=1e-3)):
                raise RuntimeError(f"{key} {name}: bootstrap differs from sacreBLEU")
            sigs[name] = str(metric.get_signature())
    return sigs["chrf"], sigs["bleu"]


def comparison_rows(system: Scored, baseline: Scored, hyps: Hyps, baseline_hyps: Hyps, data: DevtestSet,
                    name: str, baseline_eval_id: str) -> list[dict[str, Any]]:
    """Paired bootstrap vs one baseline: sacreBLEU PairedTest per direction, same procedure for the mean."""
    texts = direction_texts(data)
    rows = []
    for key in [*DIRECTION_KEYS, "mean"]:
        p_values = (sacrebleu_paired(baseline_hyps[key], hyps[key], texts[key][1])
                    if key != "mean" else None)
        for metric in ("chrf", "bleu"):
            s_score, s_samples = system.samples[(key, metric)]
            b_score, b_samples = baseline.samples[(key, metric)]
            p = p_values[metric] if p_values else paired_p_value(s_score, b_score, s_samples, b_samples)
            rows.append(_row("all", "all", key, metric, len(data.ids), s_score, comparison=name,
                             baseline_eval_id=baseline_eval_id, baseline_score=round(b_score, 4),
                             delta=round(s_score - b_score, 4), p_value=round(p, 6)))
    return rows


# --------------------------------------------------------------------------- files
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_sha256(adapter: str | Path) -> str:
    weights = Path(adapter) / ADAPTER_WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} not found")
    return sha256_file(weights)


def system_key(system: str, adapter_hash: str | None) -> str:
    return f"adapter_{adapter_hash}" if system == "adapter" else system


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_rows(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with path.open(newline="", encoding="utf-8") as f:
            if next(csv.reader(f), []) != columns:
                raise ValueError(f"{path}: columns differ from the current schema")
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n", restval="")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def write_hyps(hyps: Hyps, hyp_dir: Path) -> dict[str, str]:
    hyp_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for (s, t), key in zip(DIRECTIONS, DIRECTION_KEYS):
        path = hyp_dir / f"{s}-{t}.hyp.txt"
        path.write_text("\n".join(hyps[key]) + "\n", encoding="utf-8")
        out[key] = sha256_file(path)
    return out


def read_hyps(hyp_dir: Path, expected_sha: dict[str, str], n: int) -> Hyps:
    out = {}
    for (s, t), key in zip(DIRECTIONS, DIRECTION_KEYS):
        path = hyp_dir / f"{s}-{t}.hyp.txt"
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing")
        if sha256_file(path) != expected_sha.get(key):
            raise ValueError(f"{path}: sha256 differs from eval_log.csv")
        lines = path.read_text(encoding="utf-8").split("\n")[:-1]
        if len(lines) != n:
            raise ValueError(f"{path}: {len(lines)} lines, expected {n}")
        out[key] = lines
    return out


# --------------------------------------------------------------------------- one invocation
class Refused(SystemExit):
    """A logged refusal (exit code 2)."""


@dataclass(frozen=True)
class Request:
    system: str
    adapter: str | None
    force: bool = False


@dataclass
class Deps:
    """Injected in tests (no model, no FLORES download)."""

    git_sha: Callable[[], str]
    load_rows: Callable[[str], list[tuple[int, str, str]]] = load_devtest_rows
    make_engine: Callable[[str, str | None], Any] | None = None
    out_dir: Path = OUT_DIR
    expected_size: int = FLORES_DEVTEST_SIZE           # sentences per language (1,012)
    now: Callable[[], datetime] = lambda: datetime.now().astimezone()
    out: Callable[[str], None] = print


def real_engine(system: str, adapter: str | None) -> Any:
    from offline_translator.engines import GemmaEngine, MarianEngine

    if system == "zeroshot":
        return GemmaEngine(MODEL_ID, max_new_tokens=MAX_NEW_TOKENS)                  # greedy
    if system == "adapter":
        return GemmaEngine(MODEL_ID, adapter=adapter, max_new_tokens=MAX_NEW_TOKENS)  # merged, greedy
    if system == "marian":
        return MarianEngine()                                                         # beam 4, as on dev
    raise ValueError(system)


def engine_revision(engine: Any) -> str:
    rev = getattr(getattr(getattr(engine, "model", None), "config", None), "_commit_hash", None)
    return str(rev) if rev else ""


def latest_ok(log: list[dict[str, str]], key: str) -> dict[str, str] | None:
    ok = [r for r in log if r["system_key"] == key and r["status"] == "ok"]
    return ok[-1] if ok else None


def evaluate(req: Request, deps: Deps) -> dict[str, Any]:
    """Run one devtest evaluation (caller has checked --confirm-test-set). Always logs one row."""
    if req.system not in SYSTEMS:
        raise ValueError(f"unknown system {req.system}")
    if (req.system == "adapter") != (req.adapter is not None):
        raise ValueError("--adapter is required for --system adapter and only allowed there")
    log_path, scores_path = deps.out_dir / "eval_log.csv", deps.out_dir / "devtest_scores.csv"
    started = deps.now()
    entry: dict[str, Any] = {"started_at": started.isoformat(timespec="seconds"), "system": req.system,
                             "adapter_path": req.adapter or "", "force": req.force,
                             "flores_revision": FLORES_REVISION, "seed": SEED, "n_resamples": N_RESAMPLES,
                             "sacrebleu_version": sacrebleu.__version__}

    def finish(status: str, message: str = "") -> None:
        entry.update(status=status, message=message[:300],
                     finished_at=deps.now().isoformat(timespec="seconds"))
        append_rows(log_path, [entry], LOG_COLUMNS)

    def refuse(message: str) -> None:
        finish("refused", message)
        deps.out(f"REFUSED: {message}")
        raise Refused(2)

    sha = deps.git_sha()
    entry["git_sha"] = sha
    entry["eval_id"] = f"{req.system}_{started.strftime('%Y%m%dT%H%M%S')}"
    if sha == "unknown" or sha.endswith("-dirty"):
        refuse("uncommitted changes in src/, scripts/, configs/, pyproject.toml or uv.lock (or no git)")
    try:
        a_hash = adapter_sha256(req.adapter) if req.adapter else None
    except FileNotFoundError as exc:
        refuse(str(exc))
    key = system_key(req.system, a_hash)
    entry.update(system_key=key, adapter_sha256=a_hash or "")
    log = read_rows(log_path)
    previous = latest_ok(log, key)
    if previous and not req.force:
        refuse(f"{key} was already evaluated on devtest ({previous['eval_id']}); use --force to repeat")

    baselines: dict[str, dict[str, str]] = {}
    if req.system == "adapter":
        for b in BASELINES:
            row = latest_ok(log, b)
            if row is None:
                refuse(f"no successful devtest evaluation of {b}: run --system {b} first")
            baselines[b] = row
        entry["baseline_eval_ids"] = json.dumps({b: r["eval_id"] for b, r in baselines.items()})
    baseline_hyps: dict[str, Hyps] = {}
    for b, row in baselines.items():
        try:
            baseline_hyps[b] = read_hyps(Path(row["hyps_dir"]), json.loads(row["hyps_sha256"]),
                                         deps.expected_size)
        except (OSError, ValueError) as exc:
            refuse(f"{b} devtest outputs of {row['eval_id']} unusable: {exc}")

    hyp_dir = deps.out_dir / "hyps" / key / entry["eval_id"]
    entry["hyps_dir"] = str(hyp_dir)
    try:
        ensure_seed()
        data = build_devtest_set({lang: deps.load_rows(lang) for lang in ("en", "es", "fr")},
                                 deps.expected_size)
        n = len(data.ids)
        entry["n_per_direction"] = n
        deps.out(f"devtest: {n} sentences per language; system {key}; eval_id {entry['eval_id']}")

        engine = (deps.make_engine or real_engine)(req.system, req.adapter)
        entry["base_model_revision"] = engine_revision(engine)
        hyps: Hyps = {}
        for (s, t), k in zip(DIRECTIONS, DIRECTION_KEYS):
            srcs = data.texts[s]
            out = engine.translate(srcs, s, t, batch_size=EVAL_BATCH_SIZE)
            if len(out) != len(srcs):
                raise ValueError(f"{s}->{t}: {len(out)} outputs for {len(srcs)} sources")
            hyps[k] = out
            deps.out(f"  translated {s}->{t}")
        del engine
        entry["hyps_sha256"] = json.dumps(write_hyps(hyps, hyp_dir))

        everything = list(range(n))
        main = score_group(hyps, data, everything, "all", "all", ("chrf", "bleu", "copy_rate"))
        entry["chrf_signature"], entry["bleu_signature"] = check_sacrebleu_ci(hyps, data, main)
        rows = list(main.rows)
        if req.system == "adapter":
            for b, row in baselines.items():
                b_scored = score_group(baseline_hyps[b], data, everything, "all", "all", ("chrf", "bleu"))
                rows += comparison_rows(main, b_scored, hyps, baseline_hyps[b], data, f"vs_{b}", row["eval_id"])
            domains = group_positions(data.domains)
            thirds = length_thirds(data.texts["en"])
            lengths = group_positions(thirds.groups)
            entry["domain_group_sizes"] = json.dumps({g: len(p) for g, p in domains.items()})
            entry["length_cut_points"] = json.dumps([round(c, 3) for c in thirds.cut_points])
            entry["length_group_sizes"] = json.dumps({g: len(lengths[g]) for g in LENGTH_GROUPS if g in lengths})
            for g, pos in domains.items():
                rows += score_group(hyps, data, pos, "domain", g, ("chrf",)).rows
            for g in LENGTH_GROUPS:
                if g in lengths:
                    rows += score_group(hyps, data, lengths[g], "length", g, ("chrf",)).rows
        common = {"eval_id": entry["eval_id"], "system": req.system, "system_key": key,
                  "adapter_sha256": a_hash or "", "git_sha": sha}
        append_rows(scores_path, [{**common, **r} for r in rows], SCORE_COLUMNS)
    except BaseException as exc:          # Ctrl-C included: the attempt is still logged
        finish("failed", f"{type(exc).__name__}: {exc}")
        raise
    finish("ok", "forced repeat of " + previous["eval_id"] if previous else "")
    return {"entry": entry, "rows": rows}
