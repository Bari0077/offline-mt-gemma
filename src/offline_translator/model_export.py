"""Export the M3 models into models/: Gemma 3 270M + LoRA merged in fp32 and four OPUS-MT Marian models.

Loads only the snapshots in the local Hugging Face cache that M2 used (each repo's `refs/main`),
with the Hub in offline mode. The CLI is scripts/export_models.py. Heavy imports (torch,
transformers, peft) happen inside the functions that load models; the rest is plain Python and tested.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from offline_translator.common import DIRECTIONS, MODEL_ID

ADAPTER_DIR = Path("runs/final/final_n102400_lr3e-4_bs16_s1/adapter")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
RELEASE_ADAPTER_DIR = Path("release/adapter")
NOTICE_NAME = "NOTICE"
MODELS_DIR = Path("models")
MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = 1

GEMMA_DIR = "gemma-lora-merged"
GEMMA_VERSION_PREFIX = "gemma-3-270m-it+lora-n102400"
MARIAN_PAIRS: list[str] = [f"{src}-{tgt}" for src, tgt in DIRECTIONS]

SAFE_WEIGHTS = "model.safetensors"
BIN_WEIGHTS = "pytorch_model.bin"
SHARDED_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
# Large vocabulary files: their tokens are data, not settings, so the path check skips them.
PATH_CHECK_SKIP = {"tokenizer.json", "vocab.json"}

GEMMA_CACHE_HINT = (
    "The export uses the snapshot M2 used, from the local Hugging Face cache only. If it was deleted: "
    "accept the licence at https://huggingface.co/google/gemma-3-270m-it, run `uv run hf auth login` "
    "and `uv run hf download google/gemma-3-270m-it` (this fetches today's main, which may differ "
    "from the M2 snapshot)."
)
MARIAN_CACHE_HINT = ("The export uses the snapshot M2 used, from the local Hugging Face cache only. "
                     "If it was deleted: `uv run hf download {repo}` (today's main).")

NOTICE_TEXT = """\
Gemma 3 270M + LoRA adapter (offline-translator, Milestone 3)

This adapter is a Model Derivative of Gemma: a LoRA fine-tune of google/gemma-3-270m-it for
translation between English, Spanish and French (en-es, es-en, en-fr, fr-en).
It is a modified derivative of Gemma; the files in this folder were modified by the
offline-translator team (LoRA training on top of the original Gemma weights).

Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms

Use of this adapter, alone or merged into Gemma, is subject to the use restrictions in Section 3.2
of the Gemma Terms of Use, including the Gemma Prohibited Use Policy referenced there.

Files: adapter_config.json, adapter_model.safetensors
Base model: google/gemma-3-270m-it
"""


class ExportError(Exception):
    """A problem the user can fix (missing adapter, missing cache snapshot, bad file)."""


# --- files and digests --------------------------------------------------------------------------

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def folder_files(folder: Path) -> dict[str, str]:
    """sha256 of every file in a folder, keyed by its relative POSIX path, sorted."""
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in files}


def files_digest(files: dict[str, str]) -> str:
    """One sha256 for a folder: the digest of its sorted `name:sha256` lines."""
    lines = "".join(f"{name}:{files[name]}\n" for name in sorted(files))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def model_version(prefix: str, digest: str) -> str:
    return f"{prefix}-{digest[:12]}"


# --- path checks --------------------------------------------------------------------------------

_WINDOWS_ABS = re.compile(r"^[A-Za-z]:[\\/]")
_PERSONAL = re.compile(r"(/Users/|/home/|[A-Za-z]:[\\/]Users[\\/])")


def is_absolute_path(value: str) -> bool:
    return value.startswith(("/", "~", "\\\\")) or bool(_WINDOWS_ABS.match(value))


def is_personal_path(value: str) -> bool:
    home = os.path.expanduser("~")
    return (bool(_PERSONAL.search(value)) or value.startswith("~/")
            or (home not in ("", "/") and home in value))


def find_strings(obj: Any, check: Callable[[str], bool], where: str = "") -> list[str]:
    """Locations (keys, not values) of the strings in a JSON object for which `check` is true."""
    found: list[str] = []
    if isinstance(obj, str):
        if check(obj):
            found.append(where or "<root>")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            found += find_strings(value, check, f"{where}.{key}" if where else str(key))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found += find_strings(value, check, f"{where}[{i}]")
    return found


def personal_paths_in_folder(folder: Path) -> list[str]:
    """`file:key` for every personal path in the JSON settings files of an exported folder."""
    found: list[str] = []
    for path in sorted(folder.rglob("*.json")):
        if path.name in PATH_CHECK_SKIP:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        found += [f"{path.relative_to(folder).as_posix()}:{key}"
                  for key in find_strings(data, is_personal_path)]
    return found


# --- Hugging Face cache snapshots ---------------------------------------------------------------

@dataclass(frozen=True)
class Snapshot:
    """The cached snapshot of one Hub repo and the weights file transformers loads from it."""

    repo_id: str
    revision: str
    path: Path
    weights_file: str
    weights_sha256: str

    def as_source(self) -> dict[str, str]:
        return {"repo_id": self.repo_id, "revision": self.revision,
                "weights_file": self.weights_file, "weights_sha256": self.weights_sha256}


def default_cache_dir() -> Path:
    from huggingface_hub import constants   # honours HF_HOME / HF_HUB_CACHE

    return Path(constants.HF_HUB_CACHE)


def weights_file_for(snapshot_dir: Path) -> str:
    """The file `from_pretrained(..., use_safetensors=None)` loads from a snapshot.

    Same order as transformers 5.20.2 (modeling_utils.py, the `use_safetensors is not False`
    branch): model.safetensors if present, otherwise pytorch_model.bin. Sharded checkpoints are
    not used by our five models and are rejected.
    """
    for index in SHARDED_INDEXES:
        if (snapshot_dir / index).exists():
            raise ExportError(f"{snapshot_dir}: sharded checkpoint ({index}) is not supported.")
    for name in (SAFE_WEIGHTS, BIN_WEIGHTS):
        if (snapshot_dir / name).is_file():
            return name
    raise ExportError(f"{snapshot_dir}: no {SAFE_WEIGHTS} or {BIN_WEIGHTS}.")


def find_snapshot(repo_id: str, cache_dir: Path, hint: str = "") -> Snapshot:
    """The snapshot that `refs/main` points to in the local cache (what M2 loaded)."""
    repo_dir = cache_dir / ("models--" + repo_id.replace("/", "--"))
    ref = repo_dir / "refs" / "main"
    if not ref.is_file():
        raise ExportError(f"{repo_id}: not in the Hugging Face cache (missing {ref}). {hint}".strip())
    revision = ref.read_text(encoding="utf-8").strip()
    snapshot_dir = repo_dir / "snapshots" / revision
    if not snapshot_dir.is_dir():
        raise ExportError(f"{repo_id}: refs/main points to {revision}, but {snapshot_dir} is "
                          f"missing. {hint}".strip())
    weights = weights_file_for(snapshot_dir)
    return Snapshot(repo_id, revision, snapshot_dir, weights, sha256_file(snapshot_dir / weights))


# --- release adapter ----------------------------------------------------------------------------

def check_adapter(adapter_dir: Path) -> None:
    for name in ADAPTER_FILES:
        if not (adapter_dir / name).is_file():
            raise ExportError(f"Adapter file missing: {adapter_dir / name}")


def sanitize_adapter_config(config: dict[str, Any]) -> dict[str, Any]:
    """Base model forced to the Hub id; any other absolute or home path is an error."""
    clean = dict(config)
    clean["base_model_name_or_path"] = MODEL_ID
    bad = find_strings(clean, lambda s: is_absolute_path(s) or is_personal_path(s))
    if bad:
        raise ExportError(f"adapter_config.json contains a local path in: {', '.join(bad)}")
    return clean


def _write_if_changed(path: Path, data: bytes) -> bool:
    if path.is_file() and path.read_bytes() == data:
        return False
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def export_release_adapter(adapter_dir: Path, release_dir: Path,
                           log: Callable[[str], None] = print) -> None:
    """Copy adapter_config.json (sanitized) and adapter_model.safetensors, write NOTICE."""
    check_adapter(adapter_dir)
    release_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    config_bytes = (json.dumps(sanitize_adapter_config(config), indent=2) + "\n").encode("utf-8")
    changed = [name for name, data in [
        ("adapter_config.json", config_bytes),
        (NOTICE_NAME, NOTICE_TEXT.encode("utf-8")),
    ] if _write_if_changed(release_dir / name, data)]
    weights_src = adapter_dir / "adapter_model.safetensors"
    weights_dst = release_dir / "adapter_model.safetensors"
    if not weights_dst.is_file() or sha256_file(weights_dst) != sha256_file(weights_src):
        tmp = weights_dst.with_name(f".tmp-{weights_dst.name}")
        shutil.copyfile(weights_src, tmp)
        os.replace(tmp, weights_dst)
        changed.append(weights_dst.name)
    expected = {*ADAPTER_FILES, NOTICE_NAME}
    extra = sorted(p.name for p in release_dir.iterdir() if p.name not in expected)
    if extra:
        log(f"WARNING {release_dir}: unexpected files (not written by this script): {extra}")
    log(f"release adapter: {'updated ' + ', '.join(changed) if changed else 'up to date'} "
        f"in {release_dir}")


# --- manifest -----------------------------------------------------------------------------------

def load_manifest(models_dir: Path) -> dict[str, Any]:
    path = models_dir / MANIFEST_NAME
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"format": MANIFEST_FORMAT, "models": {}, "engines": {}}


def write_manifest(models_dir: Path, manifest: dict[str, Any]) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest["engines"] = engines_section(manifest["models"])
    data = (json.dumps(manifest, indent=2, sort_keys=False) + "\n").encode("utf-8")
    _write_if_changed(models_dir / MANIFEST_NAME, data)


def engines_section(models: dict[str, Any]) -> dict[str, Any]:
    engines: dict[str, Any] = {}
    if GEMMA_DIR in models:
        engines["gemma"] = {"model_version": models[GEMMA_DIR]["model_version"]}
    names = [f"opus-mt-{pair}" for pair in MARIAN_PAIRS]
    if all(name in models for name in names):
        digest = files_digest({name: models[name]["sha256"] for name in names})
        engines["marian"] = {"model_version": model_version("opus-mt", digest),
                             "directions": {models[n]["direction"]: models[n]["model_version"]
                                            for n in names}}
    return engines


def adapter_record(adapter_dir: Path) -> dict[str, Any]:
    shown = adapter_dir.as_posix() if not adapter_dir.is_absolute() else adapter_dir.name
    return {"path": shown,
            "files": {name: sha256_file(adapter_dir / name) for name in ADAPTER_FILES}}


def entry_is_current(entry: dict[str, Any] | None, folder: Path, snapshot: Snapshot,
                     adapter: dict[str, Any] | None = None) -> bool:
    """True when the folder matches the manifest entry and was built from the same inputs."""
    if not entry or not folder.is_dir():
        return False
    if entry.get("source") != snapshot.as_source():
        return False
    if adapter is not None and entry.get("adapter", {}).get("files") != adapter["files"]:
        return False
    return folder_files(folder) == entry.get("files")


def make_entry(folder: Path, snapshot: Snapshot, prefix: str, dtype: str,
               **extra: Any) -> dict[str, Any]:
    files = folder_files(folder)
    digest = files_digest(files)
    return {"path": folder.name, **extra, "source": snapshot.as_source(), "dtype": dtype,
            "files": files, "sha256": digest, "model_version": model_version(prefix, digest),
            "exported_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "versions": {p: metadata.version(p) for p in ("torch", "transformers", "peft")}}


def install_folder(tmp: Path, final: Path) -> None:
    """Swap a finished tmp folder into place; the old folder is removed only afterwards."""
    old = final.with_name(f".old-{final.name}")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)


# --- building (loads models; run by the user only) ----------------------------------------------

def _float32_only(model: Any, name: str) -> str:
    import torch

    dtypes = {p.dtype for p in model.parameters()}
    if dtypes != {torch.float32}:
        raise ExportError(f"{name}: expected float32 weights, got {sorted(map(str, dtypes))}")
    return "float32"


def build_gemma(tmp: Path, snapshot: Snapshot, adapter_dir: Path) -> str:
    """Base (fp32) + adapter, merged on CPU as GemmaEngine does, saved without a dtype cast."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = {"revision": snapshot.revision, "local_files_only": True}
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, use_safetensors=snapshot.weights_file == SAFE_WEIGHTS,
        **local)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    dtype = _float32_only(merged, GEMMA_DIR)
    merged.save_pretrained(tmp)
    AutoTokenizer.from_pretrained(MODEL_ID, **local).save_pretrained(tmp)   # base tokenizer, as M2
    del base, merged
    gc.collect()
    return dtype


def build_marian(tmp: Path, snapshot: Snapshot) -> str:
    """Same from_pretrained call as MarianEngine (default dtype), pinned to the M2 snapshot."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    local = {"revision": snapshot.revision, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(snapshot.repo_id, **local)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        snapshot.repo_id, use_safetensors=snapshot.weights_file == SAFE_WEIGHTS, **local)
    dtype = _float32_only(model, snapshot.repo_id)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    del model, tokenizer
    gc.collect()
    return dtype


def export_one(name: str, models_dir: Path, manifest: dict[str, Any], snapshot: Snapshot,
               build: Callable[[Path], str], prefix: str, force: bool,
               log: Callable[[str], None], **extra: Any) -> None:
    folder = models_dir / name
    entry = manifest["models"].get(name)
    if not force and entry_is_current(entry, folder, snapshot, extra.get("adapter")):
        log(f"{name}: up to date ({entry['model_version']}), skipped")
        return
    tmp = models_dir / f".tmp-{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    log(f"{name}: building from {snapshot.repo_id}@{snapshot.revision} ({snapshot.weights_file})")
    dtype = build(tmp)
    bad = personal_paths_in_folder(tmp)
    if bad:
        shutil.rmtree(tmp)
        raise ExportError(f"{name}: exported files contain a personal path in: {', '.join(bad)}")
    install_folder(tmp, folder)
    manifest["models"][name] = make_entry(folder, snapshot, prefix, dtype, **extra)
    write_manifest(models_dir, manifest)
    log(f"{name}: saved ({manifest['models'][name]['model_version']})")


def export_all(models_dir: Path = MODELS_DIR, adapter_dir: Path = ADAPTER_DIR,
               release_dir: Path = RELEASE_ADAPTER_DIR, cache_dir: Path | None = None,
               force: bool = False, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Export everything; every input is checked before the first model is loaded."""
    check_adapter(adapter_dir)
    cache_dir = cache_dir or default_cache_dir()
    gemma = find_snapshot(MODEL_ID, cache_dir, GEMMA_CACHE_HINT)
    marian = {pair: find_snapshot(f"Helsinki-NLP/opus-mt-{pair}", cache_dir,
                                  MARIAN_CACHE_HINT.format(repo=f"Helsinki-NLP/opus-mt-{pair}"))
              for pair in MARIAN_PAIRS}
    for snap in [gemma, *marian.values()]:
        log(f"source {snap.repo_id}: revision {snap.revision}, weights {snap.weights_file} "
            f"(sha256 {snap.weights_sha256[:12]}…)")

    manifest = load_manifest(models_dir)
    manifest.setdefault("models", {})
    adapter = adapter_record(adapter_dir)
    export_one(GEMMA_DIR, models_dir, manifest, gemma,
               lambda tmp: build_gemma(tmp, gemma, adapter_dir), GEMMA_VERSION_PREFIX, force, log,
               engine="gemma", adapter=adapter)
    for pair, snap in marian.items():
        export_one(f"opus-mt-{pair}", models_dir, manifest, snap,
                   lambda tmp, snap=snap: build_marian(tmp, snap), f"opus-mt-{pair}", force, log,
                   engine="marian", direction=pair)
    write_manifest(models_dir, manifest)
    export_release_adapter(adapter_dir, release_dir, log)
    return manifest


# --- verification (loads models; run by the user only) ------------------------------------------

VERIFY_SENTENCES: dict[tuple[str, str], list[str]] = {
    ("en", "es"): ["The library opens at nine o'clock on weekdays.",
                   "Please send me the report before Friday."],
    ("es", "en"): ["El tren a Madrid sale cada dos horas.",
                   "Mi hermana trabaja en un hospital cerca del río."],
    ("en", "fr"): ["We bought fresh bread at the market this morning.",
                   "The meeting has been moved to next Tuesday."],
    ("fr", "en"): ["Le musée est fermé le lundi.",
                   "Nous avons besoin de plus de temps pour finir le projet."],
}
SETTING_TOKEN_IDS = ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id")
TOKENIZER_FIELDS = ("bos_token", "eos_token", "pad_token", "bos_token_id", "eos_token_id",
                    "pad_token_id", "padding_side")


def compare_dicts(a: dict[str, Any], b: dict[str, Any], prefix: str = "") -> list[str]:
    """One line per key whose value differs (recursively); missing keys count as different."""
    lines: list[str] = []
    for key in sorted(set(a) | set(b), key=str):
        where = f"{prefix}.{key}" if prefix else str(key)
        left, right = a.get(key, "<missing>"), b.get(key, "<missing>")
        if isinstance(left, dict) and isinstance(right, dict):
            lines += compare_dicts(left, right, where)
        elif left != right:
            lines.append(f"{where}: {left!r} != {right!r}")
    return lines


def model_settings(model: Any, tokenizer: Any) -> dict[str, Any]:
    """Generation settings, special token ids and chat template that decide decoding."""
    generation = {k: v for k, v in model.generation_config.to_dict().items()
                  if k != "transformers_version" and not k.startswith("_")}
    return {"generation_config": generation,
            "config": {k: getattr(model.config, k, None) for k in SETTING_TOKEN_IDS},
            "tokenizer": {k: getattr(tokenizer, k, None) for k in TOKENIZER_FIELDS},
            "chat_template": getattr(tokenizer, "chat_template", None)}


def compare_weights(a: Any, b: Any) -> tuple[list[str], float]:
    """Keys/shapes that differ and the largest absolute difference over the common tensors."""
    sa, sb = a.state_dict(), b.state_dict()
    problems = [f"only in original: {k}" for k in sorted(set(sa) - set(sb))]
    problems += [f"only in exported: {k}" for k in sorted(set(sb) - set(sa))]
    worst = 0.0
    for key in sorted(set(sa) & set(sb)):
        ta, tb = sa[key], sb[key]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            problems.append(f"{key}: {ta.dtype}{tuple(ta.shape)} != {tb.dtype}{tuple(tb.shape)}")
            continue
        if ta.numel():
            worst = max(worst, (ta.float() - tb.float()).abs().max().item())
    return problems, worst


@dataclass
class VerifyReport:
    lines: list[str]
    ok: bool = True

    def fail(self, line: str) -> None:
        self.ok = False
        self.lines.append(f"MISMATCH {line}")

    def info(self, line: str) -> None:
        self.lines.append(line)


def _check_pair(report: VerifyReport, label: str, orig: tuple[Any, Any, Any],
                exported: tuple[Any, Any, Any], directions: list[tuple[str, str]]) -> tuple[int, int]:
    """orig/exported: (engine, model, tokenizer). Returns (identical outputs, outputs)."""
    o_engine, o_model, o_tok = orig
    e_engine, e_model, e_tok = exported
    same = 0
    total = 0
    for src, tgt in directions:
        texts = VERIFY_SENTENCES[(src, tgt)]
        a = o_engine.translate_checked(texts, src, tgt)
        b = e_engine.translate_checked(texts, src, tgt)
        for text, ga, gb in zip(texts, a, b, strict=True):
            total += 1
            if ga == gb:
                same += 1
                report.info(f"  {label} {src}->{tgt} identical  {text!r} -> {ga.text!r}"
                            f"{'  (hit limit)' if ga.hit_limit else ''}")
            else:
                report.fail(f"{label} {src}->{tgt} {text!r}: original {ga!r} vs exported {gb!r}")
    report.info(f"{label}: identical outputs {same}/{total}")
    for line in compare_dicts(model_settings(o_model, o_tok), model_settings(e_model, e_tok)):
        report.fail(f"{label} setting {line}")
    problems, worst = compare_weights(o_model, e_model)
    for line in problems:
        report.fail(f"{label} weights {line}")
    report.info(f"{label}: max abs weight difference {worst!r}")
    if worst != 0.0:
        report.fail(f"{label}: weights differ (max abs difference {worst!r})")
    return same, total


def verify(models_dir: Path = MODELS_DIR, adapter_dir: Path = ADAPTER_DIR) -> VerifyReport:
    """Exported models against the originals on CPU in fp32: outputs, settings, weights, hashes."""
    report = VerifyReport(lines=[])
    manifest = load_manifest(models_dir)
    expected = [GEMMA_DIR, *(f"opus-mt-{pair}" for pair in MARIAN_PAIRS)]
    for name in expected:
        entry = manifest["models"].get(name)
        folder = models_dir / name
        if entry is None or not folder.is_dir():
            report.fail(f"{name}: missing from {models_dir} or its manifest; run the export first")
            return report
        if folder_files(folder) != entry["files"]:
            report.fail(f"{name}: files differ from the manifest sha256")
        else:
            report.info(f"{name}: files match manifest ({entry['model_version']})")

    check_adapter(adapter_dir)
    from offline_translator.engines import GemmaEngine, MarianEngine   # loads torch

    orig = GemmaEngine(MODEL_ID, adapter=str(adapter_dir), device="cpu")
    exported = GemmaEngine(str(models_dir / GEMMA_DIR), device="cpu")
    same, total = _check_pair(report, "gemma", (orig, orig.model, orig.tokenizer),
                              (exported, exported.model, exported.tokenizer), list(VERIFY_SENTENCES))
    report.info(f"SUMMARY gemma identical: {same}/{total}")
    del orig, exported
    gc.collect()

    same = total = 0
    for src, tgt in VERIFY_SENTENCES:
        orig_m = MarianEngine(device="cpu")                          # Hub cache, as in M2
        exported_m = MarianEngine(device="cpu", model_dir=models_dir)
        o_tok, o_model = orig_m._get(src, tgt)
        e_tok, e_model = exported_m._get(src, tgt)
        s, t = _check_pair(report, f"marian {src}-{tgt}", (orig_m, o_model, o_tok),
                           (exported_m, e_model, e_tok), [(src, tgt)])
        same, total = same + s, total + t
        del orig_m, exported_m, o_model, e_model
        gc.collect()
    report.info(f"SUMMARY marian identical: {same}/{total}")
    return report
