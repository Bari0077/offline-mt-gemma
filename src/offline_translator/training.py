"""LoRA fine-tuning of Gemma 3 270M IT for en<->es and en<->fr (one adapter, four directions).

Set PYTORCH_ENABLE_MPS_FALLBACK and the MLflow environment variables *before* importing this
module (it imports torch); `scripts/train.py` does that.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
from datasets import load_dataset, load_from_disk
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

from offline_translator.common import MODEL_ID, get_device
from offline_translator.config import (LORA_RANK, PER_DEVICE_BATCH, WARMUP_RATIO, TrainSettings,
                                       grad_accum_for)
from offline_translator.data import load_sft_splits
from offline_translator.runspec import ChildSpec, TrainOutcome

MAX_LENGTH = 256          # tokens; prompt + translation
SAVE_TOTAL_LIMIT = 3


def use_bf16(settings: TrainSettings, device: str) -> bool:
    return settings.bf16 or (device == "cuda" and torch.cuda.is_bf16_supported())


def build_lora_config(rank: int) -> LoraConfig:
    return LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        target_modules="all-linear",          # q,k,v,o,gate,up,down in every layer
        task_type="CAUSAL_LM",
    )


def build_sft_config(s: TrainSettings, device: str, bf16: bool) -> SFTConfig:
    return SFTConfig(
        output_dir=s.out_dir,
        run_name=Path(s.out_dir).name,
        seed=s.seed,
        num_train_epochs=s.epochs,
        max_steps=s.max_steps,
        per_device_train_batch_size=s.batch_size,
        per_device_eval_batch_size=s.batch_size,
        gradient_accumulation_steps=s.grad_accum,
        learning_rate=s.lr,
        lr_scheduler_type="cosine",
        warmup_steps=s.warmup_steps,
        max_length=MAX_LENGTH,
        bf16=bf16,
        gradient_checkpointing=False,         # small model: speed over memory
        eval_strategy="steps" if s.eval_during_training else "no",
        eval_steps=s.eval_steps,
        save_strategy="steps" if s.save_checkpoints else "no",
        save_steps=s.eval_steps,
        save_total_limit=SAVE_TOTAL_LIMIT,
        logging_steps=s.logging_steps,
        report_to=s.report_to,
        dataloader_pin_memory=(device == "cuda"),
    )


def load_base_model(bf16: bool) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16 if bf16 else torch.float32,
        attn_implementation="eager",          # recommended for training Gemma 3
    )
    return tokenizer, model


def train(s: TrainSettings) -> Path:
    """M1 training procedure. Returns the directory of the saved final adapter."""
    set_seed(s.seed)
    device = get_device()
    bf16 = use_bf16(s, device)
    print(f"device={device}  bf16={bf16}")

    tokenizer, model = load_base_model(bf16)

    train_ds, val_ds = load_sft_splits(s.data_dir, s.max_train_samples)
    print(f"train={len(train_ds):,}  validation={len(val_ds):,}")

    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(s, device, bf16),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=build_lora_config(s.rank),
    )
    trainer.model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=True if s.resume else None)

    final_dir = Path(s.out_dir) / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved adapter to {final_dir}")
    return final_dir


# --------------------------------------------------------------------------- DoE run (child process)
class RunMonitor(TrainerCallback):
    """Wall-clock times of the first training step and the end of training; sampled MPS memory."""

    def __init__(self) -> None:
        self.first_step_at: float | None = None
        self.train_end_at: float | None = None
        self.mps_driver_peak_mb: float | None = None

    def _sample_memory(self) -> None:
        if torch.backends.mps.is_available():
            mb = torch.mps.driver_allocated_memory() / 2**20
            self.mps_driver_peak_mb = max(self.mps_driver_peak_mb or 0.0, round(mb, 1))

    def on_step_begin(self, args, state, control, **kwargs):  # noqa: ANN001
        if self.first_step_at is None:
            self.first_step_at = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
        self._sample_memory()

    def on_train_end(self, args, state, control, **kwargs):  # noqa: ANN001
        self._sample_memory()
        self.train_end_at = time.time()


def doe_settings(spec: ChildSpec) -> TrainSettings:
    """Fixed DoE settings: per-device 4 x accumulation, 10 % warm-up, no eval/checkpoints, fp32."""
    return TrainSettings(
        out_dir=str(Path(spec.attempt_dir) / "trainer"),
        epochs=1.0,
        max_steps=spec.max_steps,
        batch_size=PER_DEVICE_BATCH,
        grad_accum=grad_accum_for(spec.effective_batch),
        lr=spec.lr,
        warmup_steps=WARMUP_RATIO,
        rank=LORA_RANK,
        seed=spec.seed,
        bf16=False,
        eval_during_training=False,
        save_checkpoints=False,
        report_to="none",                   # the parent logs the finished run to MLflow
        logging_steps=spec.logging_steps,
    )


def train_doe_run(spec: ChildSpec) -> TrainOutcome:
    set_seed(spec.seed)                     # LoRA init, data order, dropout
    device = get_device()
    settings = doe_settings(spec)
    tokenizer, model = load_base_model(bf16=False)
    revision = getattr(model.config, "_commit_hash", None)

    train_ds = load_dataset("json", data_files=spec.train_file, split="train")
    if len(train_ds) != spec.n_train_examples:
        raise ValueError(f"{spec.train_file}: {len(train_ds)} examples, expected {spec.n_train_examples}")
    val_ds = load_from_disk(spec.validation)
    if spec.val_limit:
        val_ds = val_ds.select(range(min(spec.val_limit, len(val_ds))))
    print(f"device={device}  train={len(train_ds):,}  validation={len(val_ds):,}", flush=True)

    args = build_sft_config(settings, device, bf16=False)
    monitor = RunMonitor()
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tokenizer, peft_config=build_lora_config(settings.rank),
                         callbacks=[monitor])
    trainer.model.print_trainable_parameters()
    trainer.train()
    if monitor.first_step_at is None or monitor.train_end_at is None:
        raise RuntimeError("training did not run")

    t0 = time.time()
    val_loss = float(trainer.evaluate()["eval_loss"])
    val_seconds = time.time() - t0

    adapter_tmp = Path(spec.attempt_dir) / "adapter_tmp"
    trainer.save_model(str(adapter_tmp))
    tokenizer.save_pretrained(str(adapter_tmp))

    optimizer = {k: getattr(args, k) for k in ("optim", "adam_beta1", "adam_beta2", "adam_epsilon",
                                               "weight_decay", "lr_scheduler_type", "warmup_steps")}
    optimizer["optim"] = str(optimizer["optim"])
    optimizer["lr_scheduler_type"] = str(optimizer["lr_scheduler_type"])
    optimizer["warmup_steps_actual"] = args.get_warmup_steps(trainer.state.max_steps)
    outcome = TrainOutcome(
        log_history=list(trainer.state.log_history),
        val_loss=val_loss,
        global_step=trainer.state.global_step,
        first_step_at=monitor.first_step_at,
        train_seconds=monitor.train_end_at - monitor.first_step_at,
        val_seconds=val_seconds,
        adapter_tmp=adapter_tmp,
        base_model_revision=revision,
        optimizer=optimizer,
        mps_driver_peak_mb=monitor.mps_driver_peak_mb,
    )
    del trainer, model                       # free memory before the evaluation model is loaded
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return outcome
