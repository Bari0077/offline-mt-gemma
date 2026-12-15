"""model_export.py and scripts/export_models.py on tiny dummy files. No model, no network."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import offline_translator.model_export as mx
from conftest import SCRIPTS
from offline_translator.common import MODEL_ID

ADAPTER_CONFIG = {"base_model_name_or_path": "google/gemma-3-270m-it", "peft_type": "LORA",
                  "r": 16, "revision": None, "target_modules": ["q_proj", "v_proj"]}


def write(path: Path, data: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def fake_repo(cache: Path, repo_id: str, revision: str, files: dict[str, str],
              pr: dict[str, str] | None = None) -> Path:
    repo = cache / ("models--" + repo_id.replace("/", "--"))
    write(repo / "refs" / "main", revision)
    for name, content in files.items():
        write(repo / "snapshots" / revision / name, content)
    for name, content in (pr or {}).items():                 # a safetensors-conversion PR snapshot
        write(repo / "refs" / "refs" / "pr" / "4", "prsha")
        write(repo / "snapshots" / "prsha" / name, content)
    return repo


def fake_adapter(tmp_path: Path, config: dict | None = None) -> Path:
    adapter = tmp_path / "adapter"
    write(adapter / "adapter_config.json", json.dumps(config or ADAPTER_CONFIG))
    write(adapter / "adapter_model.safetensors", b"lora-weights")
    write(adapter / "README.md", "not copied")
    return adapter


def fake_cache(tmp_path: Path) -> Path:
    cache = tmp_path / "hub"
    fake_repo(cache, MODEL_ID, "gemmasha", {"model.safetensors": "g", "config.json": "{}"})
    for pair in mx.MARIAN_PAIRS:
        fake_repo(cache, f"Helsinki-NLP/opus-mt-{pair}", f"sha-{pair}",
                  {"pytorch_model.bin": f"bin {pair}", "config.json": "{}"},
                  pr={"model.safetensors": f"safe {pair}"})
    return cache


# --- digests ------------------------------------------------------------------------------------

def test_folder_digest_is_stable_and_content_sensitive(tmp_path: Path) -> None:
    write(tmp_path / "b.json", "1")
    write(tmp_path / "a" / "c.bin", "2")
    files = mx.folder_files(tmp_path)
    assert list(files) == ["a/c.bin", "b.json"]
    assert mx.files_digest(files) == mx.files_digest(dict(reversed(files.items())))
    write(tmp_path / "b.json", "changed")
    assert mx.files_digest(mx.folder_files(tmp_path)) != mx.files_digest(files)
    assert mx.model_version("opus-mt-en-es", "0123456789abcdef") == "opus-mt-en-es-0123456789ab"


# --- cache snapshots ----------------------------------------------------------------------------

def test_snapshot_uses_refs_main_and_its_bin_not_the_pr_safetensors(tmp_path: Path) -> None:
    cache = fake_cache(tmp_path)
    snap = mx.find_snapshot("Helsinki-NLP/opus-mt-en-es", cache)
    assert snap.revision == "sha-en-es" and snap.weights_file == "pytorch_model.bin"
    assert snap.weights_sha256 == mx.sha256_file(snap.path / "pytorch_model.bin")
    assert snap.as_source() == {"repo_id": "Helsinki-NLP/opus-mt-en-es", "revision": "sha-en-es",
                                "weights_file": "pytorch_model.bin",
                                "weights_sha256": snap.weights_sha256}


def test_snapshot_prefers_safetensors_like_transformers(tmp_path: Path) -> None:
    fake_repo(tmp_path, "org/both", "r1", {"model.safetensors": "s", "pytorch_model.bin": "b"})
    assert mx.find_snapshot("org/both", tmp_path).weights_file == "model.safetensors"


@pytest.mark.parametrize("files, match", [
    ({"config.json": "{}"}, "no model.safetensors or pytorch_model.bin"),
    ({"model.safetensors.index.json": "{}"}, "sharded"),
])
def test_snapshot_without_usable_weights(tmp_path: Path, files: dict, match: str) -> None:
    fake_repo(tmp_path, "org/m", "r1", files)
    with pytest.raises(mx.ExportError, match=match):
        mx.find_snapshot("org/m", tmp_path)


def test_missing_snapshot_names_repo_and_hint(tmp_path: Path) -> None:
    with pytest.raises(mx.ExportError, match="google/gemma-3-270m-it: not in the Hugging Face cache"
                       ) as info:
        mx.find_snapshot(MODEL_ID, tmp_path, mx.GEMMA_CACHE_HINT)
    assert "hf auth login" in str(info.value) and "licence" in str(info.value)
    write(tmp_path / "models--org--m" / "refs" / "main", "gone")
    with pytest.raises(mx.ExportError, match="points to gone"):
        mx.find_snapshot("org/m", tmp_path)


# --- paths --------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, personal", [
    ("/Users/someone/runs/adapter", True), ("/home/someone/x", True),
    ("C:\\Users\\someone\\x", True), ("~/models", True), (os.path.expanduser("~") + "/x", True),
    ("/tmp/Helsinki-NLP/opus-mt-en-es", False), ("google/gemma-3-270m-it", False), ("~", False),
])
def test_is_personal_path(value: str, personal: bool) -> None:
    assert mx.is_personal_path(value) is personal


def test_sanitize_adapter_config_forces_base_and_rejects_paths() -> None:
    clean = mx.sanitize_adapter_config(ADAPTER_CONFIG | {"base_model_name_or_path": "/x/gemma"})
    assert clean["base_model_name_or_path"] == MODEL_ID and clean["r"] == 16
    for bad in ("/Users/someone/adapter", "/tmp/adapter", "C:\\data"):
        with pytest.raises(mx.ExportError, match="revision") as info:
            mx.sanitize_adapter_config(ADAPTER_CONFIG | {"revision": bad})
        assert bad not in str(info.value)                     # names the key, not the value


def test_personal_paths_in_folder(tmp_path: Path) -> None:
    write(tmp_path / "config.json", json.dumps({"_name_or_path": "/tmp/Helsinki-NLP/x"}))
    write(tmp_path / "tokenizer.json", json.dumps({"vocab": ["/Users/", "~/"]}))   # vocabulary
    assert mx.personal_paths_in_folder(tmp_path) == []
    write(tmp_path / "tokenizer_config.json", json.dumps({"name_or_path": "/Users/someone/x"}))
    assert mx.personal_paths_in_folder(tmp_path) == ["tokenizer_config.json:name_or_path"]


# --- release adapter ----------------------------------------------------------------------------

def test_release_adapter_copies_two_files_and_notice(tmp_path: Path) -> None:
    adapter = fake_adapter(tmp_path, ADAPTER_CONFIG | {"base_model_name_or_path": "x/y"})
    release, log = tmp_path / "release" / "adapter", []
    mx.export_release_adapter(adapter, release, log.append)
    assert sorted(p.name for p in release.iterdir()) == ["NOTICE", "adapter_config.json",
                                                         "adapter_model.safetensors"]
    config = json.loads((release / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == MODEL_ID
    assert (release / "adapter_model.safetensors").read_bytes() == b"lora-weights"
    notice = (release / "NOTICE").read_text()
    assert "modified derivative of Gemma" in notice
    assert "Gemma Terms of Use found at gemma.ai/resources/terms" in notice
    assert "Section 3.2" in notice
    mx.export_release_adapter(adapter, release, log.append)          # idempotent
    assert log[-1].startswith("release adapter: up to date")
    write(release / "old.txt", "x")
    mx.export_release_adapter(adapter, release, log.append)
    assert any("unexpected files" in line and "old.txt" in line for line in log)


def test_missing_adapter_file_names_path(tmp_path: Path) -> None:
    adapter = fake_adapter(tmp_path)
    (adapter / "adapter_model.safetensors").unlink()
    with pytest.raises(mx.ExportError, match="adapter_model.safetensors"):
        mx.export_release_adapter(adapter, tmp_path / "release", print)


# --- export flow with fake builders --------------------------------------------------------------

@pytest.fixture
def fake_builders(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    built: list[str] = []

    def gemma(tmp: Path, snapshot: mx.Snapshot, adapter_dir: Path) -> str:
        built.append(mx.GEMMA_DIR)
        write(tmp / "model.safetensors", f"merged {snapshot.revision}")
        write(tmp / "config.json", json.dumps({"_name_or_path": MODEL_ID}))
        return "float32"

    def marian(tmp: Path, snapshot: mx.Snapshot) -> str:
        built.append(snapshot.repo_id)
        write(tmp / "model.safetensors", f"marian {snapshot.revision}")
        write(tmp / "config.json", json.dumps({"_name_or_path": "/tmp/Helsinki-NLP/x"}))
        return "float32"

    monkeypatch.setattr(mx, "build_gemma", gemma)
    monkeypatch.setattr(mx, "build_marian", marian)
    return built


def run_export(tmp_path: Path, cache: Path, **kwargs) -> dict:
    return mx.export_all(tmp_path / "models", fake_adapter(tmp_path), tmp_path / "release",
                         cache_dir=cache, log=lambda line: None, **kwargs)


def test_export_all_writes_manifest(tmp_path: Path, fake_builders: list[str]) -> None:
    manifest = run_export(tmp_path, fake_cache(tmp_path))
    models = tmp_path / "models"
    on_disk = json.loads((models / "manifest.json").read_text())
    assert on_disk == manifest
    assert sorted(manifest["models"]) == sorted([mx.GEMMA_DIR, *(f"opus-mt-{p}" for p in mx.MARIAN_PAIRS)])
    gemma = manifest["models"][mx.GEMMA_DIR]
    assert gemma["source"]["revision"] == "gemmasha"
    assert gemma["source"]["weights_file"] == "model.safetensors"
    assert gemma["dtype"] == "float32" and gemma["engine"] == "gemma"
    assert gemma["model_version"].startswith("gemma-3-270m-it+lora-n102400-")
    assert gemma["adapter"]["path"] == (tmp_path / "adapter").name     # absolute: name only
    en_es = manifest["models"]["opus-mt-en-es"]
    assert en_es["source"]["revision"] == "sha-en-es"
    assert en_es["source"]["weights_file"] == "pytorch_model.bin"      # main, not the PR snapshot
    assert en_es["sha256"] == mx.files_digest(mx.folder_files(models / "opus-mt-en-es"))
    assert en_es["model_version"] == "opus-mt-en-es-" + en_es["sha256"][:12]
    assert manifest["engines"]["gemma"]["model_version"] == gemma["model_version"]
    assert manifest["engines"]["marian"]["model_version"].startswith("opus-mt-")
    assert manifest["engines"]["marian"]["directions"]["en-es"] == en_es["model_version"]
    assert not any(p.name.startswith((".tmp-", ".old-")) for p in models.iterdir())
    assert (tmp_path / "release" / "NOTICE").is_file()


def test_export_is_safe_to_run_again(tmp_path: Path, fake_builders: list[str]) -> None:
    cache = fake_cache(tmp_path)
    first = run_export(tmp_path, cache)
    assert len(fake_builders) == 5
    second = run_export(tmp_path, cache)
    assert len(fake_builders) == 5                                     # all skipped
    assert second["models"] == first["models"]
    write(tmp_path / "models" / "opus-mt-fr-en" / "model.safetensors", "tampered")
    run_export(tmp_path, cache)
    assert fake_builders[5:] == ["Helsinki-NLP/opus-mt-fr-en"]         # only the changed one
    run_export(tmp_path, cache, force=True)
    assert len(fake_builders) == 11


def test_new_revision_or_adapter_rebuilds(tmp_path: Path, fake_builders: list[str]) -> None:
    cache = fake_cache(tmp_path)
    run_export(tmp_path, cache)
    write(cache / "models--Helsinki-NLP--opus-mt-en-fr" / "refs" / "main", "sha-new")
    write(cache / "models--Helsinki-NLP--opus-mt-en-fr" / "snapshots" / "sha-new" /
          "pytorch_model.bin", "new")
    run_export(tmp_path, cache)
    assert fake_builders[5:] == ["Helsinki-NLP/opus-mt-en-fr"]
    mx.export_all(tmp_path / "models", fake_adapter(tmp_path, ADAPTER_CONFIG | {"r": 8}),
                  tmp_path / "release", cache_dir=cache, log=lambda line: None)
    assert fake_builders[6:] == [mx.GEMMA_DIR]                         # adapter config changed
    write(tmp_path / "adapter" / "adapter_model.safetensors", b"other lora")
    mx.export_all(tmp_path / "models", tmp_path / "adapter", tmp_path / "release",
                  cache_dir=cache, log=lambda line: None)
    assert fake_builders[7:] == [mx.GEMMA_DIR]                         # adapter weights changed


def test_personal_path_in_export_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             fake_builders: list[str]) -> None:
    def leaky(tmp: Path, snapshot: mx.Snapshot) -> str:
        write(tmp / "tokenizer_config.json", json.dumps({"name_or_path": "/Users/someone/hub"}))
        return "float32"

    monkeypatch.setattr(mx, "build_marian", leaky)
    with pytest.raises(mx.ExportError, match="opus-mt-en-es.*tokenizer_config.json:name_or_path"):
        run_export(tmp_path, fake_cache(tmp_path))
    models = tmp_path / "models"
    assert not (models / "opus-mt-en-es").exists() and not (models / ".tmp-opus-mt-en-es").exists()
    assert mx.GEMMA_DIR in json.loads((models / "manifest.json").read_text())["models"]


def test_inputs_checked_before_any_build(tmp_path: Path, fake_builders: list[str]) -> None:
    cache = fake_cache(tmp_path)
    (cache / "models--Helsinki-NLP--opus-mt-fr-en" / "refs" / "main").unlink()
    with pytest.raises(mx.ExportError, match="opus-mt-fr-en"):
        run_export(tmp_path, cache)
    with pytest.raises(mx.ExportError, match="Adapter file missing"):
        mx.export_all(tmp_path / "models", tmp_path / "nope", tmp_path / "release",
                      cache_dir=cache, log=print)
    assert fake_builders == []


def test_install_folder_replaces_old(tmp_path: Path) -> None:
    write(tmp_path / "m" / "old.bin", "old")
    write(tmp_path / ".tmp-m" / "new.bin", "new")
    mx.install_folder(tmp_path / ".tmp-m", tmp_path / "m")
    assert [p.name for p in (tmp_path / "m").iterdir()] == ["new.bin"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m"]


# --- verify helpers -----------------------------------------------------------------------------

def test_compare_dicts() -> None:
    a = {"eos": [1, 106], "gen": {"do_sample": True, "top_k": 64}, "x": 1}
    assert mx.compare_dicts(a, json.loads(json.dumps(a))) == []
    b = {"eos": [1], "gen": {"do_sample": True}, "x": 1}
    assert mx.compare_dicts(a, b) == ["eos: [1, 106] != [1]", "gen.top_k: 64 != '<missing>'"]


def test_model_settings_drops_version_and_private_keys() -> None:
    gen = SimpleNamespace(to_dict=lambda: {"eos_token_id": [1, 106], "transformers_version": "5",
                                           "_from_model_config": False, "do_sample": True})
    model = SimpleNamespace(generation_config=gen,
                            config=SimpleNamespace(eos_token_id=1, pad_token_id=0, bos_token_id=2))
    tok = SimpleNamespace(eos_token="<eos>", eos_token_id=1, chat_template="{{ x }}")
    settings = mx.model_settings(model, tok)
    assert settings["generation_config"] == {"eos_token_id": [1, 106], "do_sample": True}
    assert settings["config"] == {"bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
                                  "decoder_start_token_id": None}
    assert settings["tokenizer"]["eos_token"] == "<eos>" and settings["tokenizer"]["pad_token"] is None
    assert settings["chat_template"] == "{{ x }}"


def test_verify_sentences_two_per_direction() -> None:
    from offline_translator.common import DIRECTIONS

    assert list(mx.VERIFY_SENTENCES) == DIRECTIONS
    assert all(len(texts) == 2 for texts in mx.VERIFY_SENTENCES.values())


def test_verify_without_export_fails_before_loading(tmp_path: Path) -> None:
    report = mx.verify(tmp_path / "models", tmp_path / "adapter")
    assert not report.ok and "run the export first" in report.lines[0]


# --- script -------------------------------------------------------------------------------------

def test_script_missing_adapter_exits_2(run_script, monkeypatch: pytest.MonkeyPatch, capsys,
                                        tmp_path: Path) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")            # restored after the test
    with pytest.raises(SystemExit) as info:
        run_script(SCRIPTS / "export_models.py",
                   ["--adapter", str(tmp_path / "nope"), "--models-dir", str(tmp_path / "m")])
    assert info.value.code == 2
    assert "Adapter file missing" in capsys.readouterr().err
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_script_verify_without_models_exits_1(run_script, monkeypatch: pytest.MonkeyPatch, capsys,
                                              tmp_path: Path) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with pytest.raises(SystemExit) as info:
        run_script(SCRIPTS / "export_models.py", ["--verify", "--models-dir", str(tmp_path / "m")])
    assert info.value.code == 1 and "VERIFY: FAILED" in capsys.readouterr().out
