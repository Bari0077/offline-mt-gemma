"""Latency benchmark: 4 directions x 2 engines x short/medium/long invented texts, CPU.

Each combination: 1 warm-up run, then --runs timed runs (at least 10). Writes median and p95 per
combination to results/latency/<label>.csv and prints a table.

  # in this process (real models from MODELS_DIR, CPU, fp32)
  uv run python scripts/benchmark_latency.py --mode local --label mac-m3pro-local
  # against the running app or container
  uv run python scripts/benchmark_latency.py --mode http --url http://localhost:7860 --label mac-m3pro-docker
  # new laptop check in a few minutes: 1 warm-up, 3 runs, medium text only (NOT valid for the report)
  uv run python scripts/benchmark_latency.py --mode http --label test-laptop --quick

HTTP mode records the CLIENT machine; it prints a `docker exec` command that shows the torch
version and thread count inside the container.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")    # local mode: models from local files only

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from offline_translator.benchmark import (MIN_RUNS, RESULTS_DIR, BenchmarkError,  # noqa: E402
                                          HttpTarget, LocalTarget, Settings, docker_exec_command,
                                          format_table, machine_info, output_path, run_benchmark,
                                          torch_info, write_csv)

HTTP_TIMEOUT_S = 600.0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", choices=["local", "http"], required=True)
    p.add_argument("--label", required=True,
                   help="name of this measurement, used as file name (e.g. mac-m3pro-docker)")
    p.add_argument("--url", default="http://localhost:7860", help="http mode: app URL")
    p.add_argument("--runs", type=int, default=MIN_RUNS, help=f"timed runs (at least {MIN_RUNS})")
    p.add_argument("--quick", action="store_true",
                   help="1 warm-up, 3 runs, medium text only; marked NOT valid for the report")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--overwrite", action="store_true", help="replace an existing CSV")
    p.add_argument("--container", default="<container>",
                   help="http mode: container name for the printed docker exec command")
    p.add_argument("--container-python", default="python",
                   help="http mode: Python inside the container (e.g. /app/.venv/bin/python)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    try:
        settings = Settings.make(a.label, a.runs, a.quick)
        path = output_path(settings, a.results_dir)
        if path.exists() and not a.overwrite:
            raise BenchmarkError(f"{path} exists; use another --label or --overwrite.")
        info = machine_info()
        start = time.perf_counter()
        if a.mode == "local":
            from offline_translator.app.service import LocalTranslationService, ModelsNotFoundError

            try:
                target = LocalTarget(LocalTranslationService.from_env())
            except ModelsNotFoundError as err:
                raise BenchmarkError(str(err)) from None
            info |= torch_info() | {"measured_on": "this machine (in-process)"}
        else:
            import httpx

            client = httpx.Client(base_url=a.url, timeout=HTTP_TIMEOUT_S)
            target = HttpTarget(client, a.url)
            target.check()
            info |= {"measured_on": "client machine (server: see docker exec)", "url": a.url}
        rows = run_benchmark(target, settings, info)
    except BenchmarkError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    write_csv(path, rows)
    print()
    print(format_table(rows, settings))
    print(f"\nWrote {path} ({len(rows)} rows) in {time.perf_counter() - start:.0f} s.")
    if a.mode == "http":
        print("Torch version and thread count inside the container (record them with this CSV):")
        print("  " + docker_exec_command(a.container, a.container_python))
    if settings.quick:
        print("QUICK CHECK - NOT VALID FOR THE REPORT (valid_for_report=False in the CSV).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
