"""benchmark.py and scripts/benchmark_latency.py with stub engines and a mock HTTP transport."""
from __future__ import annotations

import csv
import itertools
import json
import statistics
from pathlib import Path

import pytest

import offline_translator.benchmark as bm
from conftest import SCRIPTS
from offline_translator.app import segmenter
from offline_translator.app.contract import MAX_INPUT_CHARS, SUPPORTED_DIRECTIONS, validate_request
from offline_translator.app.service import LocalTranslationService
from test_app_service import VERSIONS, StubEngine

httpx = pytest.importorskip("httpx", reason="serve group not installed (uv sync)")


def fake_clock(step_ms: float = 10.0):
    ticks = itertools.count(start=0.0, step=step_ms / 1000)
    return lambda: next(ticks)


def local_target() -> bm.LocalTarget:
    service = LocalTranslationService(StubEngine("g"), StubEngine("m"), VERSIONS)
    return bm.LocalTarget(service, clock=fake_clock())


INFO = {"cpu": "Test CPU", "logical_cpus": 8, "os": "TestOS", "machine": "arm64", "python": "3.12",
        "torch": "2.x", "torch_threads": 6, "measured_on": "this machine (in-process)"}


# --- texts --------------------------------------------------------------------------------------

def test_texts_cover_all_source_languages_and_sizes() -> None:
    sources = {src for src, _ in SUPPORTED_DIRECTIONS}
    assert set(bm.TEXTS) == sources
    for src in sources:
        assert list(bm.TEXTS[src]) == list(bm.SIZES)
        lengths = [len(bm.TEXTS[src][size]) for size in bm.SIZES]
        assert lengths == sorted(lengths) and lengths[-1] < MAX_INPUT_CHARS
        assert "\n\n" in bm.TEXTS[src]["long"] and "\n1. " in bm.TEXTS[src]["long"]
        for size in bm.SIZES:
            assert validate_request(bm.TEXTS[src][size], src, "en" if src != "en" else "es", "gemma")


def test_every_sentence_is_below_the_segment_limit() -> None:
    """Characters >= tokens, so no sentence can reach the 128-token limit: segment counts do not
    depend on the tokenizer, and HTTP mode can count them without one."""
    for src, texts in bm.TEXTS.items():
        for size, text in texts.items():
            segments = segmenter.segments(segmenter.plan(text, 10_000))
            assert max(len(s) for s in segments) <= bm.SEGMENT_CHAR_LIMIT, (src, size)


def test_segment_counts_grow_with_size() -> None:
    for src, texts in bm.TEXTS.items():
        counts = [bm.count_segments_by_characters(texts[size]) for size in bm.SIZES]
        assert counts[0] == 1 and counts[0] < counts[1] < counts[2], (src, counts)


def test_character_count_matches_service_count() -> None:
    service = LocalTranslationService(StubEngine("g"), StubEngine("m"), VERSIONS)
    for src, tgt in SUPPORTED_DIRECTIONS:
        for size in bm.SIZES:
            text = bm.TEXTS[src][size]
            assert service.count_segments(text, src, tgt, "marian") == \
                bm.count_segments_by_characters(text)


# --- statistics and settings --------------------------------------------------------------------

def test_summarize_median_and_p95() -> None:
    values = [float(v) for v in range(1, 11)]
    result = bm.summarize(values)
    assert result == {"median_ms": 5.5, "p95_ms": pytest.approx(9.55), "min_ms": 1.0,
                      "max_ms": 10.0}
    assert result["p95_ms"] == statistics.quantiles(values, n=20, method="inclusive")[18]
    with pytest.raises(bm.BenchmarkError):
        bm.summarize([1.0])


def test_settings() -> None:
    full = bm.Settings.make("mac-local")
    assert (full.runs, full.warmup, full.sizes, full.valid_for_report) == (10, 1, bm.SIZES, True)
    quick = bm.Settings.make("laptop", runs=50, quick=True)
    assert (quick.runs, quick.warmup, quick.sizes, quick.valid_for_report) == (3, 1, ("medium",),
                                                                              False)
    with pytest.raises(bm.BenchmarkError, match="at least 10"):
        bm.Settings.make("x", runs=9)
    for bad in ["", "a b", "../x", "x" * 65, "-x"]:
        with pytest.raises(bm.BenchmarkError, match="--label"):
            bm.check_label(bad)


# --- run ----------------------------------------------------------------------------------------

def test_run_benchmark_full_matrix() -> None:
    target = local_target()
    settings = bm.Settings.make("unit", runs=10)
    rows = bm.run_benchmark(target, settings, INFO, log=lambda line: None)
    assert len(rows) == 2 * 4 * 3
    assert {(r["engine"], r["direction"], r["size"]) for r in rows} == {
        (e, f"{s}-{t}", size) for e in ("gemma", "marian") for s, t in SUPPORTED_DIRECTIONS
        for size in bm.SIZES}
    calls = target.service._engines
    assert sum(len(c.calls) for c in calls.values()) == 24 * 11          # 1 warm-up + 10 runs
    row = rows[0]
    assert set(row) == set(bm.COLUMNS)
    assert row["median_ms"] == 10.0 and row["p95_ms"] == 10.0             # fake clock: 10 ms each
    assert row["valid_for_report"] is True and row["timed_runs"] == 10 and row["warmup_runs"] == 1
    assert row["cpu"] == "Test CPU" and row["torch_threads"] == 6 and row["mode"] == "local"
    marian = next(r for r in rows if r["engine"] == "marian" and r["direction"] == "fr-en")
    assert marian["model_version"] == "opus-mt-fr-en-v1"
    assert [r["segments"] for r in rows[:3]] == [
        bm.count_segments_by_characters(bm.TEXTS["en"][s]) for s in bm.SIZES]


def test_quick_run_is_marked_invalid(tmp_path: Path) -> None:
    settings = bm.Settings.make("laptop", quick=True)
    rows = bm.run_benchmark(local_target(), settings, INFO, log=lambda line: None)
    assert len(rows) == 8 and {r["size"] for r in rows} == {"medium"}
    assert all(r["valid_for_report"] is False and r["timed_runs"] == 3 for r in rows)
    path = bm.output_path(settings, tmp_path)
    assert path.name == "laptop.quick.csv"
    assert bm.format_table(rows, settings).startswith("QUICK CHECK - NOT VALID FOR THE REPORT")


def test_csv_and_table(tmp_path: Path) -> None:
    settings = bm.Settings.make("unit")
    rows = bm.run_benchmark(local_target(), settings, INFO, log=lambda line: None)
    path = bm.output_path(settings, tmp_path)
    bm.write_csv(path, rows)
    with open(path, encoding="utf-8") as handle:
        read = list(csv.DictReader(handle))
    assert list(read[0]) == bm.COLUMNS and len(read) == 24
    assert read[0]["valid_for_report"] == "True"
    table = bm.format_table(rows, settings)
    assert "NOT VALID" not in table and "median_ms" in table and "p95_ms" in table
    assert len(table.splitlines()) == 1 + 2 + 24
    text_fragments = [t[:20] for texts in bm.TEXTS.values() for t in texts.values()]
    assert not any(f in path.read_text(encoding="utf-8") for f in text_fragments)


# --- HTTP target --------------------------------------------------------------------------------

def mock_client(status: int = 200, payload: dict | None = None, seen: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/engines":
            return httpx.Response(200, json=[{"id": "gemma"}, {"id": "marian"}])
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        return httpx.Response(status, json=payload or {
            "translation": "x", "engine": body["engine"], "model_version": "v-http",
            "latency_ms": 7.0})

    return httpx.Client(base_url="http://app", transport=httpx.MockTransport(handler))


def test_http_target_posts_translate_requests() -> None:
    seen: list = []
    target = bm.HttpTarget(mock_client(seen=seen), "http://app", clock=fake_clock(20))
    assert [e["id"] for e in target.check()] == ["gemma", "marian"]
    m = target.translate("Hello.", "en", "fr", "marian")
    assert m == bm.Measurement(20.0, 7.0, "v-http")
    assert seen == [{"text": "Hello.", "source": "en", "target": "fr", "engine": "marian"}]
    assert target.count_segments(bm.TEXTS["es"]["medium"], "es", "en", "gemma") == 4


def test_http_error_names_status_and_code_not_text() -> None:
    target = bm.HttpTarget(mock_client(400, {"code": "text_too_long", "message": "m"}), "http://app")
    with pytest.raises(bm.BenchmarkError, match=r"HTTP 400 \(text_too_long\)") as info:
        target.translate("PRIVATE-TEXT", "en", "es", "gemma")
    assert "PRIVATE-TEXT" not in str(info.value)


def test_http_unreachable_is_clear() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    client = httpx.Client(base_url="http://app", transport=httpx.MockTransport(refuse))
    with pytest.raises(bm.BenchmarkError, match="cannot reach http://app: ConnectError"):
        bm.HttpTarget(client, "http://app").check()


# --- machine info -------------------------------------------------------------------------------

def test_cpu_from_cpuinfo() -> None:
    assert bm.cpu_from_cpuinfo("processor\t: 0\nmodel name\t: AMD Ryzen 7 5800X\n") == \
        "AMD Ryzen 7 5800X"
    assert bm.cpu_from_cpuinfo("processor\t: 0\nCPU part\t: 0xd40\n") == "CPU part 0xd40"
    assert bm.cpu_from_cpuinfo("") == ""


def test_machine_info_and_docker_command() -> None:
    info = bm.machine_info()
    assert set(info) == {"cpu", "logical_cpus", "os", "machine", "python"} and info["cpu"]
    command = bm.docker_exec_command("translator", "/app/.venv/bin/python")
    assert command.startswith("docker exec translator /app/.venv/bin/python -c ")
    assert "torch.__version__" in command and "torch.get_num_threads()" in command


# --- script -------------------------------------------------------------------------------------

def run_cli(run_script, argv: list[str]) -> int:
    with pytest.raises(SystemExit) as info:
        run_script(SCRIPTS / "benchmark_latency.py", argv)
    return info.value.code


def test_script_rejects_too_few_runs(run_script, capsys, tmp_path: Path) -> None:
    code = run_cli(run_script, ["--mode", "http", "--label", "x", "--runs", "5",
                                "--results-dir", str(tmp_path)])
    assert code == 2 and "at least 10" in capsys.readouterr().err


def test_script_refuses_to_overwrite(run_script, capsys, tmp_path: Path) -> None:
    (tmp_path / "x.csv").write_text("old")
    code = run_cli(run_script, ["--mode", "http", "--label", "x", "--results-dir", str(tmp_path)])
    assert code == 2 and "--overwrite" in capsys.readouterr().err


def test_script_http_unreachable(run_script, capsys, tmp_path: Path) -> None:
    code = run_cli(run_script, ["--mode", "http", "--label", "x", "--url", "http://127.0.0.1:9",
                                "--results-dir", str(tmp_path)])
    assert code == 2 and "cannot reach http://127.0.0.1:9" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_script_local_without_models(run_script, monkeypatch: pytest.MonkeyPatch, capsys,
                                     tmp_path: Path) -> None:
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "none"))
    code = run_cli(run_script, ["--mode", "local", "--label", "x", "--results-dir", str(tmp_path)])
    assert code == 2 and "Models folder not found" in capsys.readouterr().err
