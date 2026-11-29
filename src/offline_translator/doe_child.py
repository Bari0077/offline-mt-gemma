"""One DoE run in its own process: train -> validation loss -> dev evaluation -> metrics file.

Started by the parent (`offline_translator.runner`) as
    python -m offline_translator.doe_child <attempt_dir>/spec.json
Exit code 0 and a metrics file mean success. Any exception exits non-zero (a failure).
A diverged run (non-finite or exploding loss) is a valid result, not a failure.
"""
from __future__ import annotations

import os

# Must be set before torch is imported (torch is only imported inside the real train/eval functions).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import math
import resource
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

from offline_translator.evaluation import DevResult
from offline_translator.runspec import ChildSpec, TrainOutcome

EXPLOSION_FACTOR = 3.0      # diverged if a logged training loss exceeds 3x the first logged loss
PACKAGES = ["torch", "transformers", "trl", "peft", "accelerate", "datasets", "sacrebleu", "numpy"]

TrainFn = Callable[[ChildSpec], TrainOutcome]
EvalFn = Callable[[ChildSpec, Path, bool], DevResult]
SwapFn = Callable[[], float | None]


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def detect_divergence(log_history: list[dict], val_loss: float,
                      factor: float = EXPLOSION_FACTOR) -> tuple[bool, str]:
    """Diverged = any logged loss or grad norm non-finite, non-finite validation loss,
    or a logged training loss above `factor` x the first logged one."""
    losses = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    for step, value in losses:
        if not _finite(value):
            return True, f"non-finite training loss at step {step}"
    for h in log_history:
        if "grad_norm" in h and not _finite(h["grad_norm"]):
            return True, f"non-finite gradient norm at step {h['step']}"
    if not _finite(val_loss):
        return True, "non-finite validation loss"
    if losses:
        first = losses[0][1]
        step, peak = max(losses, key=lambda sv: sv[1])
        if peak > factor * first:
            return True, f"training loss {peak:.3g} at step {step} > {factor:g} x first logged loss {first:.3g}"
    return False, ""


def peak_rss_mb() -> float:
    """Peak resident memory of this process (ru_maxrss is bytes on macOS, KiB on Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / 2**20 if sys.platform == "darwin" else rss / 2**10, 1)


_SWAP_USED = re.compile(r"used\s*=\s*([\d.]+)([KMG])")
_TO_MB = {"K": 1 / 1024, "M": 1.0, "G": 1024.0}


def parse_swapusage(text: str) -> float | None:
    """`total = 3072.00M  used = 1426.62M  free = ...` (macOS `sysctl -n vm.swapusage`) -> 1426.6."""
    m = _SWAP_USED.search(text)
    return round(float(m.group(1)) * _TO_MB[m.group(2)], 1) if m else None


def swap_used_mb(run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> float | None:
    """Swap in use on the machine (MB), a covariate for slow runs; None if it cannot be read."""
    try:
        out = run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_swapusage(out.stdout)


def package_versions() -> dict[str, str]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "missing"
    return out


def finalize_adapter(tmp: Path, final: Path) -> None:
    """Move the evaluated adapter to its final place (replacing an older one)."""
    if final.exists():
        shutil.rmtree(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, final)


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_child(spec: ChildSpec, train_fn: TrainFn, eval_fn: EvalFn,
              swap_fn: SwapFn = swap_used_mb) -> dict[str, Any]:
    swap_start = swap_fn()
    outcome = train_fn(spec)
    diverged, reason = detect_divergence(outcome.log_history, outcome.val_loss)
    if diverged:
        print(f"[{spec.run_id}] DIVERGED: {reason} (valid result; evaluating anyway)", flush=True)

    t0 = time.time()
    dev = eval_fn(spec, outcome.adapter_tmp, diverged)
    eval_seconds = time.time() - t0
    if dev.failed_directions and not diverged:
        raise RuntimeError(f"generation failed for {dev.failed_directions} in a non-diverged run")

    metrics: dict[str, Any] = {
        "run_id": spec.run_id,
        "mode": spec.mode,
        "attempt": spec.attempt,
        "n_train_examples": spec.n_train_examples,
        "total_steps": outcome.global_step,
        **dev.columns(),
        "val_loss": outcome.val_loss,
        "sec_per_step": outcome.train_seconds / outcome.global_step,
        "train_seconds": round(outcome.train_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "val_seconds": round(outcome.val_seconds, 2),
        "load_seconds": round(outcome.first_step_at - spec.spawned_at, 2),
        "peak_rss_mb": peak_rss_mb(),
        "mps_driver_peak_mb": outcome.mps_driver_peak_mb,
        "swap_start_mb": swap_start,          # child start, before the model is loaded
        "swap_end_mb": swap_fn(),             # after dev evaluation
        "diverged": diverged,
        "divergence_reason": reason,
        "failed_directions": dev.failed_directions,
        "dev_sentences": {s.key: s.n for s in dev.scores},
        "ms_per_sentence": {s.key: s.ms_per_sentence for s in dev.scores},
        "chrf_signature": dev.chrf_signature,
        "bleu_signature": dev.bleu_signature,
        "base_model_revision": outcome.base_model_revision,
        "optimizer": outcome.optimizer,
        "package_versions": package_versions(),
        "log_history": outcome.log_history,
    }
    finalize_adapter(outcome.adapter_tmp, Path(spec.adapter_dir))     # only after evaluation succeeded
    write_json_atomic(Path(spec.metrics_path), metrics)
    print(f"[{spec.run_id}] done: chrf_mean={metrics['chrf_mean']} val_loss={outcome.val_loss:.4f} "
          f"diverged={diverged}", flush=True)
    return metrics


# --------------------------------------------------------------------------- real implementations
def real_train(spec: ChildSpec) -> TrainOutcome:
    from offline_translator.training import train_doe_run
    return train_doe_run(spec)


def real_evaluate(spec: ChildSpec, adapter_dir: Path, diverged: bool) -> DevResult:
    from offline_translator.common import MODEL_ID
    from offline_translator.data import load_flores_dev_set
    from offline_translator.engines import GemmaEngine
    from offline_translator.evaluation import EVAL_BATCH_SIZE, MAX_NEW_TOKENS, score_dev

    dev = load_flores_dev_set()
    try:
        engine = GemmaEngine(MODEL_ID, adapter=str(adapter_dir), max_new_tokens=MAX_NEW_TOKENS)
    except Exception:
        if not diverged:
            raise
        n = spec.dev_limit or len(dev["en"])
        print(f"[{spec.run_id}] could not build the engine (diverged run): all directions scored 0")
        return DevResult.all_failed(n)
    return score_dev(engine, dev, limit=spec.dev_limit, batch_size=EVAL_BATCH_SIZE,
                     tolerate_errors=diverged, hyp_dir=Path(spec.attempt_dir) / "hyps")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m offline_translator.doe_child <spec.json>", file=sys.stderr)
        return 2
    spec = ChildSpec.load(args[0])
    print(f"[{spec.run_id}] attempt {spec.attempt}: lr={spec.lr} effective_batch={spec.effective_batch} "
          f"seed={spec.seed} mode={spec.mode}", flush=True)
    run_child(spec, real_train, real_evaluate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
