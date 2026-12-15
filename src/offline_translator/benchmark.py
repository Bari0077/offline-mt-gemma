"""Latency benchmark for the M3 app: 4 directions x 2 engines x short/medium/long invented texts.

Local mode measures LocalTranslationService in this process; HTTP mode measures a running app or
container through POST /v1/translate. Each combination: warm-up run(s), then timed runs; the CSV
holds median and p95 per combination. The CLI is scripts/benchmark_latency.py.
"""
from __future__ import annotations

import csv
import os
import platform
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from offline_translator.app import segmenter
from offline_translator.app.contract import SUPPORTED_DIRECTIONS, EngineId

RESULTS_DIR = Path("results/latency")
SIZES = ("short", "medium", "long")
ENGINES = tuple(e.value for e in EngineId)
MIN_RUNS = 10
QUICK_RUNS = 3
QUICK_SIZES = ("medium",)
SEGMENT_CHAR_LIMIT = 128      # every sentence below is at most this long (see tests)

# Invented texts (no FLORES, no user data). Every sentence has at most 128 characters, so no text
# reaches the 128-token sentence limit and the segment count does not depend on the tokenizer.
TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "short": "The train to the airport leaves every twenty minutes.",
        "medium": ("Our office will be closed on Monday for maintenance work. Customers can still "
                   "send their questions by email. We will answer all messages on Tuesday morning."),
        "long": (
            "Welcome to the spring meeting of the city garden club.\n"
            "This year we have planned more activities than ever before. The first workshop is "
            "about growing tomatoes on a small balcony. Members who joined last month are "
            "especially welcome.\n"
            "\n"
            "Please bring the following items:\n"
            "1. A pair of gloves and a small shovel.\n"
            "2. Seeds or young plants that you want to share with others.\n"
            "3. A bottle of water, because the greenhouse can get very warm.\n"
            "\n"
            "The meeting starts at ten in the morning and ends around one in the afternoon. "
            "Coffee and fresh bread will be served during the break. If it rains, we will move "
            "to the hall next to the library. Children can join a separate activity with the "
            "youth group. Parking is free for the whole day, but the spaces near the entrance "
            "fill up quickly.\n"
            "\n"
            "Thank you for helping us keep the neighbourhood green."),
    },
    "es": {
        "short": "El tren al aeropuerto sale cada veinte minutos.",
        "medium": ("Nuestra oficina estará cerrada el lunes por trabajos de mantenimiento. Los "
                   "clientes pueden enviar sus preguntas por correo electrónico. ¿Tiene una duda "
                   "urgente? Llame al número de siempre."),
        "long": (
            "Bienvenidos a la reunión de primavera del club de jardinería de la ciudad.\n"
            "Este año hemos preparado más actividades que nunca. El primer taller trata sobre "
            "cómo cultivar tomates en un balcón pequeño. ¡Los socios nuevos son especialmente "
            "bienvenidos!\n"
            "\n"
            "Por favor, traigan lo siguiente:\n"
            "1. Un par de guantes y una pala pequeña.\n"
            "2. Semillas o plantas jóvenes que quieran compartir con los demás.\n"
            "3. Una botella de agua, porque el invernadero puede ser muy caluroso.\n"
            "\n"
            "La reunión empieza a las diez de la mañana y termina hacia la una de la tarde. "
            "Durante la pausa habrá café y pan recién hecho. Si llueve, nos trasladaremos a la "
            "sala que está junto a la biblioteca. La Sra. Gómez organiza una actividad aparte "
            "para los niños. ¿Necesita aparcar? El aparcamiento es gratuito todo el día.\n"
            "\n"
            "Gracias por ayudarnos a mantener verde el barrio."),
    },
    "fr": {
        "short": "Le train pour l'aéroport part toutes les vingt minutes.",
        "medium": ("Notre bureau sera fermé lundi pour des travaux d'entretien. Les clients "
                   "peuvent toujours envoyer leurs questions par courriel. Nous répondrons à tous "
                   "les messages mardi matin."),
        "long": (
            "Bienvenue à la réunion de printemps du club de jardinage de la ville.\n"
            "Cette année, nous avons prévu plus d'activités que jamais. Le premier atelier porte "
            "sur la culture des tomates sur un petit balcon. Les nouveaux membres sont "
            "particulièrement bienvenus.\n"
            "\n"
            "Merci d'apporter les objets suivants :\n"
            "1. Une paire de gants et une petite pelle.\n"
            "2. Des graines ou de jeunes plantes à partager avec les autres.\n"
            "3. Une bouteille d'eau, car il peut faire très chaud dans la serre.\n"
            "\n"
            "La réunion commence à dix heures du matin et se termine vers une heure de "
            "l'après-midi. Du café et du pain frais seront servis pendant la pause. S'il pleut, "
            "nous irons dans la salle à côté de la bibliothèque. M. Martin propose une activité "
            "séparée pour les enfants. Le parking est gratuit toute la journée.\n"
            "\n"
            "Merci de nous aider à garder le quartier vert."),
    },
}

COLUMNS = [
    "label", "valid_for_report", "mode", "measured_on", "url", "cpu", "logical_cpus", "os",
    "machine", "python", "torch", "torch_threads", "timestamp_utc",
    "engine", "model_version", "direction", "size", "chars", "segments", "warmup_runs",
    "timed_runs", "warmup_ms", "median_ms", "p95_ms", "min_ms", "max_ms",
    "server_median_ms", "server_p95_ms",
]


class BenchmarkError(Exception):
    """A failed request or bad setting; never contains the benchmark text."""


@dataclass(frozen=True)
class Measurement:
    wall_ms: float          # local: around service.translate; HTTP: request round trip
    server_ms: float        # latency_ms reported by the service
    model_version: str


class Target(Protocol):
    mode: str

    def translate(self, text: str, source: str, target: str, engine: str) -> Measurement: ...

    def count_segments(self, text: str, source: str, target: str, engine: str) -> int: ...


@dataclass(frozen=True)
class Settings:
    label: str
    runs: int = MIN_RUNS
    warmup: int = 1
    sizes: tuple[str, ...] = SIZES
    quick: bool = False

    @classmethod
    def make(cls, label: str, runs: int = MIN_RUNS, quick: bool = False) -> Settings:
        if quick:
            return cls(check_label(label), QUICK_RUNS, 1, QUICK_SIZES, True)
        if runs < MIN_RUNS:
            raise BenchmarkError(f"--runs must be at least {MIN_RUNS} (use --quick for a check).")
        return cls(check_label(label), runs)

    @property
    def valid_for_report(self) -> bool:
        return not self.quick and self.runs >= MIN_RUNS


def check_label(label: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", label):
        raise BenchmarkError("--label: 1-64 characters, letters, digits, '.', '_' or '-'.")
    return label


# --- statistics ---------------------------------------------------------------------------------

def summarize(values: list[float]) -> dict[str, float]:
    """Median, p95, min, max. p95: statistics.quantiles(n=20, method="inclusive")[18], i.e. linear
    interpolation between the closest ranks (with 10 runs: between the 9th and 10th value)."""
    if len(values) < 2:
        raise BenchmarkError("at least 2 timed runs are needed for p95")
    return {"median_ms": statistics.median(values),
            "p95_ms": statistics.quantiles(values, n=20, method="inclusive")[18],
            "min_ms": min(values), "max_ms": max(values)}


# --- machine info -------------------------------------------------------------------------------

def cpu_from_cpuinfo(text: str) -> str:
    """CPU name from Linux /proc/cpuinfo ("model name", else "Hardware"/"CPU part" on arm64)."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() not in fields:
            fields[key.strip()] = value.strip()
    for key in ("model name", "Hardware", "Model", "CPU part"):
        if fields.get(key):
            return fields[key] if key != "CPU part" else f"CPU part {fields[key]}"
    return ""


def cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=True, timeout=5).stdout.strip()
        if system == "Linux":
            name = cpu_from_cpuinfo(Path("/proc/cpuinfo").read_text(encoding="utf-8",
                                                                     errors="replace"))
            if name:
                return name
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def machine_info() -> dict[str, Any]:
    return {"cpu": cpu_name(), "logical_cpus": os.cpu_count() or "", "os": platform.platform(),
            "machine": platform.machine(), "python": platform.python_version()}


def torch_info() -> dict[str, Any]:
    import torch

    return {"torch": torch.__version__, "torch_threads": torch.get_num_threads()}


def docker_exec_command(container: str = "<container>", python: str = "python") -> str:
    """Shows torch version, thread count and CPUs inside the container (a new process gets the
    same torch defaults as the app, which does not change the thread count)."""
    code = ("import os, torch; print('torch', torch.__version__, 'threads', "
            "torch.get_num_threads(), 'cpus', os.cpu_count())")
    return f'docker exec {container} {python} -c "{code}"'


# --- targets ------------------------------------------------------------------------------------

def count_segments_by_characters(text: str) -> int:
    """Segment count without a tokenizer: equal to the service's count for TEXTS (see tests)."""
    from offline_translator.app.service import MAX_SEGMENT_TOKENS

    lines = segmenter.plan(text.strip(), MAX_SEGMENT_TOKENS, len)
    return sum(1 for s in segmenter.segments(lines) if segmenter.has_letters(s))


class LocalTarget:
    mode = "local"

    def __init__(self, service: Any, clock: Callable[[], float] = time.perf_counter) -> None:
        self.service = service
        self.clock = clock

    def translate(self, text: str, source: str, target: str, engine: str) -> Measurement:
        start = self.clock()
        result = self.service.translate(text, source, target, engine)
        return Measurement((self.clock() - start) * 1000, result.latency_ms, result.model_version)

    def count_segments(self, text: str, source: str, target: str, engine: str) -> int:
        return self.service.count_segments(text, source, target, engine)


class HttpTarget:
    mode = "http"

    def __init__(self, client: Any, url: str, clock: Callable[[], float] = time.perf_counter) -> None:
        self.client = client            # httpx.Client with base_url=url
        self.url = url
        self.clock = clock

    def check(self) -> list[dict[str, Any]]:
        """GET /health and /v1/engines; clear error when the app is not reachable."""
        try:
            health = self.client.get("/health")
            engines = self.client.get("/v1/engines")
        except Exception as err:      # noqa: BLE001 - httpx transport errors
            raise BenchmarkError(f"cannot reach {self.url}: {type(err).__name__}") from None
        if health.status_code != 200 or engines.status_code != 200:
            raise BenchmarkError(f"{self.url}: /health {health.status_code}, "
                                 f"/v1/engines {engines.status_code}")
        return engines.json()

    def translate(self, text: str, source: str, target: str, engine: str) -> Measurement:
        start = self.clock()
        response = self.client.post("/v1/translate", json={"text": text, "source": source,
                                                           "target": target, "engine": engine})
        wall_ms = (self.clock() - start) * 1000
        if response.status_code != 200:
            try:
                code = response.json().get("code", "?")
            except ValueError:
                code = "?"
            raise BenchmarkError(f"{engine} {source}->{target}: HTTP {response.status_code} ({code})")
        data = response.json()
        return Measurement(wall_ms, float(data["latency_ms"]), data["model_version"])

    def count_segments(self, text: str, source: str, target: str, engine: str) -> int:
        return count_segments_by_characters(text)


# --- run ----------------------------------------------------------------------------------------

def combinations(settings: Settings) -> list[tuple[str, str, str, str]]:
    return [(engine, src, tgt, size) for engine in ENGINES for src, tgt in SUPPORTED_DIRECTIONS
            for size in settings.sizes]


def run_benchmark(target: Target, settings: Settings, info: dict[str, Any],
                  log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """One row per combination. `info`: machine/torch fields and mode details for every row."""
    rows: list[dict[str, Any]] = []
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    combos = combinations(settings)
    for n, (engine, src, tgt, size) in enumerate(combos, start=1):
        text = TEXTS[src][size]
        warmup = [target.translate(text, src, tgt, engine) for _ in range(settings.warmup)]
        timed = [target.translate(text, src, tgt, engine) for _ in range(settings.runs)]
        wall = summarize([m.wall_ms for m in timed])
        server = summarize([m.server_ms for m in timed])
        row = {c: "" for c in COLUMNS} | info | {
            "label": settings.label, "valid_for_report": settings.valid_for_report,
            "mode": target.mode, "timestamp_utc": stamp, "engine": engine,
            "model_version": timed[-1].model_version, "direction": f"{src}-{tgt}", "size": size,
            "chars": len(text), "segments": target.count_segments(text, src, tgt, engine),
            "warmup_runs": settings.warmup, "timed_runs": settings.runs,
            "warmup_ms": round(warmup[0].wall_ms, 1) if warmup else "",
            **{k: round(v, 1) for k, v in wall.items()},
            "server_median_ms": round(server["median_ms"], 1),
            "server_p95_ms": round(server["p95_ms"], 1)}
        rows.append(row)
        log(f"[{n}/{len(combos)}] {engine} {src}-{tgt} {size}: median {row['median_ms']} ms, "
            f"p95 {row['p95_ms']} ms")
    return rows


def output_path(settings: Settings, results_dir: Path = RESULTS_DIR) -> Path:
    return results_dir / (f"{settings.label}.quick.csv" if settings.quick else f"{settings.label}.csv")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows: list[dict[str, Any]], settings: Settings) -> str:
    header = ["engine", "direction", "size", "chars", "segments", "median_ms", "p95_ms",
              "server_median_ms"]
    body = [[str(row[c]) for c in header] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in body)) for i, h in enumerate(header)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.rjust(w) if i >= 3 else v.ljust(w)
                        for i, (v, w) in enumerate(zip(r, widths, strict=True))) for r in body]
    first = rows[0] if rows else {}
    title = (f"{settings.label}: {first.get('mode', '')} on {first.get('cpu', '')}, "
             f"{settings.warmup} warm-up + {settings.runs} timed runs per row")
    if settings.quick:
        title = "QUICK CHECK - NOT VALID FOR THE REPORT\n" + title
    return title + "\n" + "\n".join(lines)
