"""scripts/run_doe.py end to end with the fake child: dry run, smoke + size table, design checks."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

import offline_translator.runner as runner
from conftest import REPO, SCRIPTS
from offline_translator.doe import load_doe_config, make_design, write_design_csv

FAKE_CHILD = Path(__file__).parent / "fake_child.py"


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The run_doe module, run in a temporary folder with a 64-example subset and the fake child."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "doe.yaml"
    config.write_text((REPO / "configs/doe.yaml").read_text().replace("pairs_per_lp: 3200", "pairs_per_lp: 16"))
    cfg = load_doe_config(config)
    train = tmp_path / cfg.train_file
    train.parent.mkdir(parents=True)
    train.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(64)))
    sha = tmp_path / cfg.sha256_file
    sha.parent.mkdir(parents=True)
    sha.write_text(f"{hashlib.sha256(train.read_bytes()).hexdigest()}  {cfg.train_file}\n")

    monkeypatch.setenv("FAKE_CHILD_CALLS", str(tmp_path / "calls.txt"))
    monkeypatch.setenv("FAKE_CHILD_PLAN", "{}")
    monkeypatch.setattr(runner, "CHILD_CMD", [sys.executable, str(FAKE_CHILD)])
    spec = importlib.util.spec_from_file_location("run_doe", SCRIPTS / "run_doe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    logged: list[dict] = []
    monkeypatch.setattr(module, "log_to_mlflow", logged.append)
    module.logged, module.cfg, module.config = logged, cfg, str(config)
    return module


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_dry_run(cli, tmp_path: Path) -> None:
    assert cli.main(["--config", cli.config, "--dry-run"]) == 0
    out = rows(tmp_path / "results/doe/dry_run.csv")
    assert [r["run_id"] for r in out] == ["dry_lr1e-3_bs16", "dry_lr1e-3_bs64"]
    assert {r["seed"] for r in out} == {"99"}
    spec = json.loads((tmp_path / "runs/doe_dry_run/dry_lr1e-3_bs16/attempt1/spec.json").read_text())
    assert (spec["max_steps"], spec["dev_limit"], spec["val_limit"], spec["logging_steps"]) == (20, 50, 100, 5)
    assert [p["experiment"] for p in cli.logged] == ["m2-doe-dry-run"] * 2
    # a second dry run starts fresh instead of resuming
    assert cli.main(["--config", cli.config, "--dry-run"]) == 0
    assert len(rows(tmp_path / "results/doe/dry_run.csv")) == 2


def test_smoke_prints_size_table(cli, tmp_path: Path, capsys) -> None:
    assert cli.main(["--config", cli.config, "--smoke"]) == 0
    out = rows(tmp_path / "results/doe/smoke.csv")
    assert [r["run_id"] for r in out] == ["smoke_lr1e-3_bs16", "smoke_lr1e-3_bs64"]
    spec = json.loads((tmp_path / "runs/doe_smoke/smoke_lr1e-3_bs64/attempt1/spec.json").read_text())
    assert (spec["max_steps"], spec["dev_limit"], spec["val_limit"], spec["seed"]) == (-1, None, None, 99)
    text = capsys.readouterr().out
    assert "TRAINING-SIZE TABLE" in text and "32,000" in text and "You decide" in text
    assert cli.main(["--config", cli.config, "--size-table"]) == 0
    assert "TRAINING-SIZE TABLE" in capsys.readouterr().out


def test_design_mode_checks(cli, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="make_design"):
        cli.main(["--config", cli.config, "--allow-dirty"])          # no design.csv yet
    design = make_design(cli.cfg)
    write_design_csv(design[:-1], tmp_path / cli.cfg.design_csv)
    with pytest.raises(SystemExit, match="does not match"):
        cli.main(["--config", cli.config, "--allow-dirty"])
    write_design_csv(design, tmp_path / cli.cfg.design_csv)
    assert cli.main(["--config", cli.config, "--only", design[3].run.run_id, "--allow-dirty"]) == 0
    assert [r["run_id"] for r in rows(tmp_path / "results/doe/results.csv")] == [design[3].run.run_id]
    with pytest.raises(SystemExit, match="no such run_id"):
        cli.main(["--config", cli.config, "--only", "b9_lr1e-3_bs16", "--allow-dirty"])


def test_subset_checks(cli, tmp_path: Path) -> None:
    train = tmp_path / cli.cfg.train_file
    train.write_text(train.read_text() + "{}\n")
    with pytest.raises(SystemExit, match="does not match"):
        cli.main(["--config", cli.config, "--dry-run"])
    train.unlink()
    with pytest.raises(SystemExit, match="make_subset"):
        cli.main(["--config", cli.config, "--dry-run"])


def test_timeout_from_config_and_override(cli, capsys) -> None:
    assert cli.main(["--config", cli.config, "--dry-run"]) == 0
    assert "timeout=120 min" in capsys.readouterr().out
    assert cli.main(["--config", cli.config, "--dry-run", "--timeout-min", "7"]) == 0
    assert "timeout=7 min" in capsys.readouterr().out
