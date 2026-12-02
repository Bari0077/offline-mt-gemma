"""Devtest evaluation on synthetic data: checks, refusals, logging, sacreBLEU-equivalent statistics.

No model and no FLORES+ download: the loader and the engine are fakes.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from sacrebleu.metrics import CHRF
from sacrebleu.significance import PairedTest
from sacrebleu.significance import estimate_ci as sacrebleu_estimate_ci

from conftest import SCRIPTS
from offline_translator import devtest_eval as de

N = 30                                   # synthetic sentences per language (real devtest: 1,012)
DOMAINS = ("wikinews", "wikivoyage", "wikibooks")
WORDS = {"en": "the cat dog house runs sleeps quickly green river city old new".split(),
         "es": "el gato perro casa corre duerme rapido verde rio ciudad viejo nuevo".split(),
         "fr": "le chat chien maison court dort vite vert riviere ville vieux neuf".split()}


def synthetic_rows(n: int = N, seed: int = 0) -> dict[str, list[tuple[int, str, str]]]:
    rng = random.Random(seed)
    lengths = [rng.randint(2, 14) for _ in range(n)]
    picks = [[rng.randrange(12) for _ in range(k)] for k in lengths]
    return {lang: [(i, " ".join(WORDS[lang][w] for w in picks[i]) + ".", DOMAINS[i % 3]) for i in range(n)]
            for lang in ("en", "es", "fr")}


ROWS = synthetic_rows()
REF = {lang: [t for _, t, _ in rows] for lang, rows in ROWS.items()}


class FakeEngine:
    """Quality per system: `keep` = share of sentences translated perfectly, the rest truncated."""

    def __init__(self, keep: float) -> None:
        self.keep = keep

    def translate(self, texts: list[str], src: str, tgt: str, batch_size: int = 16) -> list[str]:
        assert batch_size == 16
        idx = {t: i for i, t in enumerate(REF[src])}
        out = []
        for t in texts:
            i = idx[t]
            ref = REF[tgt][i]
            out.append(ref if (i * 7 % 10) / 10 < self.keep else " ".join(ref.split()[:1]))
        return out


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.out_dir = tmp_path / "results/devtest"
        self.loaded: list[str] = []
        self.engines: list[tuple[str, str | None]] = []
        self.sha = "abc123"
        self.fail_engine = False
        self._t = datetime(2026, 12, 2, 9, 0, 0)

    def now(self) -> datetime:
        self._t += timedelta(seconds=1)
        return self._t

    def load_rows(self, lang: str) -> list[tuple[int, str, str]]:
        self.loaded.append(lang)
        return ROWS[lang]

    def make_engine(self, system: str, adapter: str | None) -> FakeEngine:
        self.engines.append((system, adapter))
        if self.fail_engine:
            raise RuntimeError("MPS backend out of memory")
        return FakeEngine({"zeroshot": 0.2, "marian": 0.9, "adapter": 0.6}[system])

    def deps(self) -> de.Deps:
        return de.Deps(git_sha=lambda: self.sha, load_rows=self.load_rows, make_engine=self.make_engine,
                       out_dir=self.out_dir, now=self.now, out=lambda s: None, expected_size=N)

    def log(self) -> list[dict[str, str]]:
        return de.read_rows(self.out_dir / "eval_log.csv")

    def scores(self) -> list[dict[str, str]]:
        return de.read_rows(self.out_dir / "devtest_scores.csv")


@pytest.fixture
def h(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    monkeypatch.setenv("SACREBLEU_SEED", "12345")
    return Harness(tmp_path)


@pytest.fixture
def adapter(tmp_path: Path) -> Path:
    path = tmp_path / "runs/final/x/adapter"
    path.mkdir(parents=True)
    (path / de.ADAPTER_WEIGHTS).write_bytes(b"fake weights")
    return path


def run(h: Harness, system: str, adapter: Path | None = None, force: bool = False) -> dict:
    return de.evaluate(de.Request(system, str(adapter) if adapter else None, force), h.deps())


# --------------------------------------------------------------------------- data checks
def test_devtest_size_is_1012() -> None:
    assert de.FLORES_DEVTEST_SIZE == 1012
    data = de.build_devtest_set(synthetic_rows(1012))
    assert len(data.ids) == 1012 and len(data.domains) == 1012
    with pytest.raises(ValueError, match="997 sentences, expected 1012"):
        de.build_devtest_set(synthetic_rows(997))


def test_devtest_set_alignment_checks() -> None:
    rows = synthetic_rows()
    bad_ids = {**rows, "fr": [(i + 100, t, d) for i, t, d in rows["fr"]]}
    with pytest.raises(ValueError, match="not aligned"):
        de.build_devtest_set(bad_ids, N)
    bad_domain = {**rows, "es": [(i, t, "other" if i == 3 else d) for i, t, d in rows["es"]]}
    with pytest.raises(ValueError, match="domains differ"):
        de.build_devtest_set(bad_domain, N)
    dup = {**rows, "en": [(0, t, d) for _, t, d in rows["en"]]}
    with pytest.raises(ValueError, match="duplicate"):
        de.build_devtest_set(dup, N)


def test_devtest_file_paths() -> None:
    assert [de.devtest_file(x) for x in ("en", "es", "fr")] == \
        ["devtest/eng_Latn.jsonl", "devtest/spa_Latn.jsonl", "devtest/fra_Latn.jsonl"]


def test_length_thirds() -> None:
    english = ["x" * n for n in (10, 20, 30, 40, 50, 60)]
    thirds = de.length_thirds(english)
    assert thirds.cut_points == pytest.approx(tuple(np.quantile([10, 20, 30, 40, 50, 60], [1 / 3, 2 / 3])))
    assert thirds.groups == ["short", "short", "medium", "medium", "long", "long"]
    assert de.group_positions(thirds.groups) == {"long": [4, 5], "medium": [2, 3], "short": [0, 1]}


# --------------------------------------------------------------------------- statistics = sacreBLEU
def test_estimate_ci_matches_sacrebleu() -> None:
    samples = np.random.default_rng(1).normal(50, 2, 1000)
    mean, half = sacrebleu_estimate_ci(samples)
    ci = de.estimate_ci(samples)
    assert (ci.bs_mean, ci.ci_half) == pytest.approx((mean, half))
    assert ci.ci_high - ci.ci_low == pytest.approx(2 * half)


def test_bootstrap_matches_sacrebleu_corpus_score(monkeypatch) -> None:
    monkeypatch.setenv("SACREBLEU_SEED", "12345")
    hyps = FakeEngine(0.5).translate(REF["en"], "en", "es")
    score, samples = de.metric_samples("chrf", hyps, REF["es"], de.resample_indices(N))
    s = CHRF(word_order=2).corpus_score(hyps, [REF["es"]], n_bootstrap=1000)
    ci = de.estimate_ci(samples)
    assert score == pytest.approx(s.score)
    assert (ci.bs_mean, ci.ci_half) == pytest.approx((float(s._mean), float(s._ci)), abs=1e-3)


def test_paired_p_value_matches_sacrebleu(monkeypatch) -> None:
    monkeypatch.setenv("SACREBLEU_SEED", "12345")
    bl = FakeEngine(0.2).translate(REF["en"], "en", "fr")
    sy = FakeEngine(0.6).translate(REF["en"], "en", "fr")
    idxs = de.resample_indices(N)
    bs, bsmp = de.metric_samples("chrf", bl, REF["fr"], idxs)
    ss, ssmp = de.metric_samples("chrf", sy, REF["fr"], idxs)
    _, res = PairedTest([("bl", bl), ("sys", sy)], {"chrf": CHRF(word_order=2)}, [REF["fr"]],
                        test_type="bs", n_samples=1000)()
    assert de.paired_p_value(ss, bs, ssmp, bsmp) == pytest.approx(res["chrF2++"][1].p_value)
    assert de.sacrebleu_paired(bl, sy, REF["fr"])["chrf"] == pytest.approx(res["chrF2++"][1].p_value)


def test_copy_rate_bootstrap() -> None:
    hyps = ["a", "b", "x", "y"]
    score, samples = de.metric_samples("copy_rate", hyps, ["a", "b ", "c", "d"], de.resample_indices(4))
    assert score == 0.5 and samples.shape == (1000,) and 0 <= samples.min() <= samples.max() <= 1


def test_wrong_seed_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("SACREBLEU_SEED", "7")
    with pytest.raises(RuntimeError, match="SACREBLEU_SEED"):
        de.ensure_seed()


# --------------------------------------------------------------------------- invocations
def test_baseline_evaluation_and_logging(h: Harness) -> None:
    result = run(h, "zeroshot")
    log = h.log()
    assert len(log) == 1 and list(log[0]) == de.LOG_COLUMNS
    e = log[0]
    assert (e["status"], e["system_key"], e["git_sha"], e["n_per_direction"], e["seed"], e["n_resamples"]) == \
        ("ok", "zeroshot", "abc123", str(N), "12345", "1000")
    assert "bs:1000|seed:12345" in e["chrf_signature"] and "version:2.6.0" in e["bleu_signature"]
    hyp_dir = Path(e["hyps_dir"])
    assert hyp_dir.is_relative_to(h.out_dir / "hyps")
    assert sorted(p.name for p in hyp_dir.iterdir()) == ["en-es.hyp.txt", "en-fr.hyp.txt", "es-en.hyp.txt",
                                                        "fr-en.hyp.txt"]
    scores = h.scores()
    assert list(scores[0]) == de.SCORE_COLUMNS and len(scores) == 15        # 3 metrics x (4 + mean)
    assert {r["comparison"] for r in scores} == {"none"} and {r["group_type"] for r in scores} == {"all"}
    mean_chrf = next(r for r in result["rows"] if r["direction"] == "mean" and r["metric"] == "chrf")
    per_dir = [r["score"] for r in result["rows"] if r["metric"] == "chrf" and r["direction"] != "mean"]
    assert mean_chrf["score"] == pytest.approx(np.mean(per_dir), abs=1e-3)
    assert mean_chrf["ci_low"] <= mean_chrf["bs_mean"] <= mean_chrf["ci_high"]
    assert h.engines == [("zeroshot", None)]


def test_repeat_refused_unless_force(h: Harness) -> None:
    run(h, "marian")
    h.loaded.clear()
    with pytest.raises(SystemExit):
        run(h, "marian")
    assert h.loaded == [] and len(h.engines) == 1                        # nothing loaded on refusal
    assert h.log()[-1]["status"] == "refused" and "already evaluated" in h.log()[-1]["message"]
    run(h, "marian", force=True)
    last = h.log()[-1]
    assert (last["status"], last["force"]) == ("ok", "True") and "forced repeat" in last["message"]
    assert len(h.log()) == 3


def test_failed_evaluation_logged_and_does_not_block(h: Harness) -> None:
    h.fail_engine = True
    with pytest.raises(RuntimeError, match="out of memory"):
        run(h, "zeroshot")
    assert h.log()[-1]["status"] == "failed" and "out of memory" in h.log()[-1]["message"]
    h.fail_engine = False
    run(h, "zeroshot")                                                   # no --force needed
    assert [r["status"] for r in h.log()] == ["failed", "ok"]


def test_dirty_tree_refused(h: Harness) -> None:
    h.sha = "abc123-dirty"
    with pytest.raises(SystemExit):
        run(h, "zeroshot")
    assert h.loaded == [] and h.engines == []
    assert h.log()[0]["status"] == "refused" and "uncommitted" in h.log()[0]["message"]


def test_adapter_needs_baselines_first(h: Harness, adapter: Path) -> None:
    with pytest.raises(SystemExit):
        run(h, "adapter", adapter)
    run(h, "zeroshot")
    with pytest.raises(SystemExit):
        run(h, "adapter", adapter)
    assert [r["status"] for r in h.log()] == ["refused", "ok", "refused"]
    assert "run --system marian first" in h.log()[-1]["message"]
    assert h.engines == [("zeroshot", None)]


def test_adapter_full_evaluation(h: Harness, adapter: Path) -> None:
    run(h, "zeroshot")
    run(h, "marian")
    result = run(h, "adapter", adapter)
    e = h.log()[-1]
    assert e["status"] == "ok" and e["adapter_sha256"] == de.sha256_file(adapter / de.ADAPTER_WEIGHTS)
    assert e["system_key"] == f"adapter_{e['adapter_sha256']}"
    assert set(json.loads(e["baseline_eval_ids"])) == {"zeroshot", "marian"}
    assert json.loads(e["domain_group_sizes"]) == {"wikibooks": 10, "wikinews": 10, "wikivoyage": 10}
    assert len(json.loads(e["length_cut_points"])) == 2
    assert sum(json.loads(e["length_group_sizes"]).values()) == N

    rows = [r for r in h.scores() if r["eval_id"] == e["eval_id"]]
    assert len(rows) == 15 + 20 + 15 + 15        # all + 2 comparisons x 5 x 2 metrics + domains + thirds
    comp = [r for r in rows if r["comparison"] != "none"]
    assert {r["comparison"] for r in comp} == {"vs_zeroshot", "vs_marian"}
    assert all(0 < float(r["p_value"]) <= 1 for r in comp)
    vs_zs = next(r for r in comp if r["comparison"] == "vs_zeroshot" and r["direction"] == "en_es"
                 and r["metric"] == "chrf")
    assert float(vs_zs["delta"]) > 0 and float(vs_zs["p_value"]) < 0.05
    subgroups = [r for r in rows if r["group_type"] in ("domain", "length")]
    assert {r["metric"] for r in subgroups} == {"chrf"}
    assert {r["group"] for r in subgroups} == {*DOMAINS, "short", "medium", "long"}
    assert all(r["ci_low"] != "" for r in subgroups)
    assert result["entry"]["n_per_direction"] == N

    # the same weights at another path are the same system: refused
    other = adapter.parent.parent / "copy"
    other.mkdir()
    (other / de.ADAPTER_WEIGHTS).write_bytes(b"fake weights")
    with pytest.raises(SystemExit):
        run(h, "adapter", other)
    assert "already evaluated" in h.log()[-1]["message"]


def test_tampered_baseline_outputs_refused(h: Harness, adapter: Path) -> None:
    run(h, "zeroshot")
    run(h, "marian")
    hyp = Path(h.log()[0]["hyps_dir"]) / "en-es.hyp.txt"
    hyp.write_text(hyp.read_text().replace(".", "!"))
    h.loaded.clear()
    with pytest.raises(SystemExit):
        run(h, "adapter", adapter)
    assert h.loaded == [] and "unusable" in h.log()[-1]["message"]


def test_missing_adapter_weights_refused(h: Harness, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run(h, "adapter", tmp_path / "nowhere")
    assert h.log()[-1]["status"] == "refused" and de.ADAPTER_WEIGHTS in h.log()[-1]["message"]


# --------------------------------------------------------------------------- CLI
@pytest.fixture
def cli():
    spec = importlib.util.spec_from_file_location("eval_devtest_cli", SCRIPTS / "eval_devtest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_requires_confirmation(cli, h: Harness, capsys) -> None:
    assert cli.main(["--system", "zeroshot"], deps=h.deps()) == 2
    assert "--confirm-test-set" in capsys.readouterr().out
    assert h.loaded == [] and h.engines == [] and not h.out_dir.exists()


def test_cli_adapter_argument_rules(cli, h: Harness) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--system", "adapter", "--confirm-test-set"], deps=h.deps())
    with pytest.raises(SystemExit):
        cli.main(["--system", "zeroshot", "--adapter", "x", "--confirm-test-set"], deps=h.deps())
    assert not h.out_dir.exists()


def test_cli_end_to_end(cli, h: Harness, adapter: Path, capsys) -> None:
    for system in ("zeroshot", "marian"):
        assert cli.main(["--system", system, "--confirm-test-set"], deps=h.deps()) == 0
    assert cli.main(["--system", "adapter", "--adapter", str(adapter), "--confirm-test-set"], deps=h.deps()) == 0
    out = capsys.readouterr().out
    assert "vs_marian" in out and "95% CI" in out
    assert [r["status"] for r in h.log()] == ["ok", "ok", "ok"]
    with h.out_dir.joinpath("devtest_scores.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 15 + 15 + 65
