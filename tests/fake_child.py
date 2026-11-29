"""Stand-in for `python -m offline_translator.doe_child`: the real `run_child`, with fake training
and a fake engine (no model). Behaviour per run_id and attempt comes from $FAKE_CHILD_PLAN:
ok | crash | sleep | no_metrics | diverged | eval_crash.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from offline_translator.doe_child import run_child
from offline_translator.evaluation import DevResult, score_dev
from offline_translator.runspec import ChildSpec, TrainOutcome

DEV = {
    "en": ["The cat sleeps.", "It is raining today.", "We open at nine."],
    "es": ["El gato duerme.", "Hoy llueve.", "Abrimos a las nueve."],
    "fr": ["Le chat dort.", "Il pleut aujourd'hui.", "Nous ouvrons à neuf heures."],
}


class FakeEngine:
    def __init__(self, fail_langs: set[str]) -> None:
        self.fail_langs = fail_langs

    def translate(self, texts: list[str], src: str, tgt: str, batch_size: int = 16) -> list[str]:
        if src in self.fail_langs or tgt in self.fail_langs:
            raise RuntimeError("probability tensor contains nan")
        return DEV[tgt][:len(texts)] if src == "en" else list(texts)   # perfect en->X, copies X->en


def main() -> int:
    spec = ChildSpec.load(sys.argv[1])
    plan = json.loads(os.environ.get("FAKE_CHILD_PLAN", "{}")).get(spec.run_id, ["ok"])
    behaviour = plan[min(spec.attempt, len(plan)) - 1]
    with open(os.environ["FAKE_CHILD_CALLS"], "a", encoding="utf-8") as f:
        f.write(f"{spec.run_id} {spec.attempt} {behaviour}\n")
    print(f"fake child {spec.run_id} attempt {spec.attempt}: {behaviour}", flush=True)

    if behaviour == "crash":
        print("RuntimeError: MPS backend out of memory", flush=True)
        return 3
    if behaviour == "sleep":
        time.sleep(120)
    if behaviour == "no_metrics":
        return 0
    diverged = behaviour == "diverged"

    def train(s: ChildSpec) -> TrainOutcome:
        tmp = Path(s.attempt_dir) / "adapter_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "adapter_model.safetensors").write_bytes(b"fake")
        second = float("nan") if diverged else 1.5
        history = [{"step": 5, "loss": 2.0, "grad_norm": 1.0, "learning_rate": 1e-3},
                   {"step": 10, "loss": second, "grad_norm": 1.0, "learning_rate": 5e-4}]
        return TrainOutcome(history, float("nan") if diverged else 1.7, 10, time.time(), 2.0, 0.5,
                            tmp, "fake-revision", {"optim": "adamw_torch_fused"}, None)

    def evaluate(s: ChildSpec, adapter: Path, div: bool) -> DevResult:
        assert adapter.exists()
        fail = {"fr"} if div else ({"es"} if behaviour == "eval_crash" else set())
        return score_dev(FakeEngine(fail), DEV, limit=s.dev_limit, tolerate_errors=div)

    run_child(spec, train, evaluate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
