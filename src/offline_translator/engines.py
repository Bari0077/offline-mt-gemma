"""Translation engines: Gemma (base / base+adapter / merged) and OPUS-MT Marian specialists."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from offline_translator.common import MODEL_ID, get_device, user_messages

MARIAN_REPO = "Helsinki-NLP/opus-mt-{src}-{tgt}"
MARIAN_DIR = "opus-mt-{src}-{tgt}"          # folder name inside a local model directory
MARIAN_MAX_NEW_TOKENS = 256


class Engine(Protocol):
    def translate(self, texts: list[str], src: str, tgt: str, batch_size: int = 16) -> list[str]: ...


@dataclass(frozen=True)
class Generated:
    """One output and whether generation stopped at the new-token limit instead of at EOS."""

    text: str
    hit_limit: bool


def stop_token_ids(model: Any) -> set[int]:
    """EOS ids that end generation: generation_config first, then the model config (int or list)."""
    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = getattr(model.config, "eos_token_id", None)
    ids = eos if isinstance(eos, (list, tuple)) else [eos]
    return {int(i) for i in ids if i is not None}


def hit_limit(new_tokens: Sequence[int], max_new_tokens: int, stop_ids: set[int]) -> bool:
    """True when a row used every allowed new token and contains no stop token (output cut off)."""
    return len(new_tokens) >= max_new_tokens and not any(t in stop_ids for t in new_tokens)


def chat_prompt(tokenizer: Any, text: str, src: str, tgt: str) -> str:
    """Inference prompt: the training prompt in Gemma's chat template, ready for the model's reply."""
    return tokenizer.apply_chat_template(user_messages(text, src, tgt),
                                         tokenize=False, add_generation_prompt=True)


class GemmaEngine:
    """Decoder-only translator using the exact chat prompt from training."""

    def __init__(self, model_path: str = MODEL_ID, adapter: str | None = None,
                 device: str | None = None, max_new_tokens: int = 256) -> None:
        self.device = device or get_device()
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.padding_side = "left"                 # required for batched generation
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
        if adapter:
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def translate_checked(self, texts: list[str], src: str, tgt: str,
                          batch_size: int = 16) -> list[Generated]:
        stop_ids = stop_token_ids(self.model)
        outputs: list[Generated] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            prompts = [chat_prompt(self.tokenizer, t, src, tgt) for t in batch]
            enc = self.tokenizer(prompts, return_tensors="pt", padding=True,
                                 add_special_tokens=False).to(self.device)  # template adds <bos>
            generated = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                            do_sample=False)                 # greedy
            new_tokens = generated[:, enc["input_ids"].shape[1]:]
            decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for row, text in zip(new_tokens.tolist(), decoded, strict=True):
                outputs.append(Generated(" ".join(text.split()),
                                         hit_limit(row, self.max_new_tokens, stop_ids)))
        return outputs

    def translate(self, texts: list[str], src: str, tgt: str, batch_size: int = 16) -> list[str]:
        return [g.text for g in self.translate_checked(texts, src, tgt, batch_size)]


class MarianEngine:
    """One OPUS-MT model per direction, loaded on demand.

    Default: from the Hugging Face Hub (cache), one direction in memory at a time (as in M1/M2).
    `model_dir`: load `model_dir/opus-mt-{src}-{tgt}` from local files only.
    `keep_loaded`: keep every direction that was loaded in memory.
    """

    def __init__(self, device: str | None = None, num_beams: int = 4,
                 model_dir: str | Path | None = None, keep_loaded: bool = False) -> None:
        self.device = device or get_device()
        self.num_beams = num_beams
        self.max_new_tokens = MARIAN_MAX_NEW_TOKENS
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.keep_loaded = keep_loaded
        self._loaded: dict[str, tuple] = {}

    def source(self, src: str, tgt: str) -> str:
        """The Hub repo id, or the local folder (which must exist) when `model_dir` is set."""
        if self.model_dir is None:
            return MARIAN_REPO.format(src=src, tgt=tgt)
        path = self.model_dir / MARIAN_DIR.format(src=src, tgt=tgt)
        if not path.is_dir():
            raise FileNotFoundError(f"Marian model folder not found: {path}")
        return str(path)

    def _get(self, src: str, tgt: str) -> tuple:
        name = self.source(src, tgt)
        if name not in self._loaded:
            local = {"local_files_only": True} if self.model_dir is not None else {}
            tok = AutoTokenizer.from_pretrained(name, **local)
            model = AutoModelForSeq2SeqLM.from_pretrained(name, **local).to(self.device).eval()
            if self.keep_loaded:
                self._loaded[name] = (tok, model)
            else:
                self._loaded = {name: (tok, model)}
        return self._loaded[name]

    def tokenizer_for(self, src: str, tgt: str) -> Any:
        """The tokenizer of one direction (loads that direction if needed)."""
        return self._get(src, tgt)[0]

    @torch.inference_mode()
    def translate_checked(self, texts: list[str], src: str, tgt: str,
                          batch_size: int = 16) -> list[Generated]:
        tok, model = self._get(src, tgt)
        stop_ids = stop_token_ids(model)
        outputs: list[Generated] = []
        for start in range(0, len(texts), batch_size):
            enc = tok(texts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=512).to(self.device)
            generated = model.generate(**enc, num_beams=self.num_beams,
                                       max_new_tokens=self.max_new_tokens)
            decoded = tok.batch_decode(generated, skip_special_tokens=True)
            for row, text in zip(generated.tolist(), decoded, strict=True):
                # row[0] is the decoder start token, not a generated one
                outputs.append(Generated(text.strip(),
                                         hit_limit(row[1:], self.max_new_tokens, stop_ids)))
        return outputs

    def translate(self, texts: list[str], src: str, tgt: str, batch_size: int = 16) -> list[str]:
        return [g.text for g in self.translate_checked(texts, src, tgt, batch_size)]
