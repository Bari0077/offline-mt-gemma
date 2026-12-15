"""Export the M3 models into models/ and the final LoRA adapter into release/adapter/.

Uses only the snapshots in the local Hugging Face cache that M2 used (offline, nothing is downloaded):
  - models/gemma-lora-merged/   Gemma 3 270M + LoRA (final_n102400), merged on CPU, saved in fp32
  - models/opus-mt-{en-es,es-en,en-fr,fr-en}/   OPUS-MT Marian, fp32
  - models/manifest.json        source repo, revision, weights file, sha256, model_version per model
  - release/adapter/            adapter_config.json, adapter_model.safetensors, NOTICE

  uv run python scripts/export_models.py            # export (skips models that are up to date)
  uv run python scripts/export_models.py --force    # rebuild every model
  uv run python scripts/export_models.py --verify   # CPU check: exported vs original
"""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"   # before huggingface_hub is imported: cache only, no Hub calls

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from offline_translator.model_export import (ADAPTER_DIR, MODELS_DIR, RELEASE_ADAPTER_DIR,  # noqa: E402
                                             ExportError, export_all, verify)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    p.add_argument("--adapter", type=Path, default=ADAPTER_DIR)
    p.add_argument("--release-dir", type=Path, default=RELEASE_ADAPTER_DIR)
    p.add_argument("--force", action="store_true", help="rebuild models that are up to date")
    p.add_argument("--verify", action="store_true",
                   help="compare the exported models with the originals on CPU (no export)")
    a = p.parse_args(argv)
    try:
        if a.verify:
            report = verify(a.models_dir, a.adapter)
            print("\n".join(report.lines))
            print("VERIFY: OK, exported models are identical" if report.ok else "VERIFY: FAILED")
            return 0 if report.ok else 1
        export_all(a.models_dir, a.adapter, a.release_dir, force=a.force)
    except ExportError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    print(f"Done. Manifest: {a.models_dir / 'manifest.json'}. "
          f"Next: uv run python scripts/export_models.py --verify")
    return 0


if __name__ == "__main__":
    sys.exit(main())
