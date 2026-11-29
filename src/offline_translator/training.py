"""LoRA fine-tuning of Gemma 3 270M IT for en<->es and en<->fr (one adapter, four directions).

Set PYTORCH_ENABLE_MPS_FALLBACK and the MLflow environment variables *before* importing this
module (it imports torch); `scripts/train.py` does that.
"""
from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from offline_translator.common import MODEL_ID, get_device
from offline_translator.config import TrainSettings
from offline_translator.data import load_sft_splits

MAX_LENGTH = 256          # tokens; prompt + translation
LOGGING_STEPS = 25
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
        logging_steps=LOGGING_STEPS,
        report_to="mlflow",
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
