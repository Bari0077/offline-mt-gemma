"""Synthetic results: real schema, deterministic, never written to results.csv."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from conftest import REPO, SCRIPTS
from offline_translator.analysis.fake import DEFAULT_SEED, make_fake_rows, write_fake_results
from offline_translator.doe import RESULT_COLUMNS, load_doe_config, make_design
from offline_translator.evaluation import DIRECTION_KEYS

CFG = load_doe_config(REPO / "configs" / "doe.yaml")


def _key(rows: list[dict]) -> list[tuple]:
    return [tuple("nan" if isinstance(v, float) and math.isnan(v) else v for v in r.values())
            for r in rows]


def test_schema_and_design() -> None:
    rows = make_fake_rows(CFG)
    assert len(rows) == 45
    assert all(list(r) == RESULT_COLUMNS for r in rows)
    assert [r["run_id"] for r in rows] == [d.run.run_id for d in make_design(CFG)]
    assert [r["global_order"] for r in rows] == list(range(1, 46))
    for r in rows:
        mean = sum(r[f"chrf_{k}"] for k in DIRECTION_KEYS) / 4
        assert r["chrf_mean"] == pytest.approx(mean, abs=1e-3)
        assert r["status"] == "ok" and r["diverged"] is False


def test_deterministic_for_a_seed() -> None:
    assert _key(make_fake_rows(CFG, DEFAULT_SEED)) == _key(make_fake_rows(CFG, DEFAULT_SEED))
    assert _key(make_fake_rows(CFG, 1)) != _key(make_fake_rows(CFG, 2))


def test_noise_level_is_plausible() -> None:
    df = pd.DataFrame(make_fake_rows(CFG))
    within_sd = df.groupby(["lr", "effective_batch"])["chrf_mean"].std().mean()
    assert 0.05 < within_sd < 0.4


def test_diverged_runs() -> None:
    rows = make_fake_rows(CFG, n_diverged=2)
    diverged = [r for r in rows if r["diverged"]]
    assert len(diverged) == 2
    assert all(r["lr"] == "1e-3" and r["chrf_mean"] < 20 for r in diverged)


def test_refuses_results_csv(tmp_path) -> None:
    with pytest.raises(ValueError, match="results.csv"):
        write_fake_results(make_fake_rows(CFG), tmp_path / "results.csv")
    assert not (tmp_path / "results.csv").exists()


def test_cli(tmp_path, run_script) -> None:
    out = tmp_path / "fake_results.csv"
    run_script(SCRIPTS / "make_fake_results.py", ["--out", str(out), "--n-diverged", "1"])
    df = pd.read_csv(out)
    assert list(df.columns) == RESULT_COLUMNS and len(df) == 45
    assert int(df["diverged"].sum()) == 1
    with pytest.raises(SystemExit, match="refusing"):
        run_script(SCRIPTS / "make_fake_results.py", ["--out", str(tmp_path / "results.csv")])
