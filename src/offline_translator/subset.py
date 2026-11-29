"""The fixed DoE training subset, built from the M1 SFT data only.

Input: an M1 SFT dataset (`data/sft_full/train`): conversational prompt/completion examples,
each cleaned pair present twice (a->b and b->a). This module recovers the pairs from the en->X
examples, samples the same number per language pair, and expands them to both directions again.
It never touches any evaluation data.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset

from offline_translator.common import LANG_NAMES, OPUS_PAIRS, build_prompt, user_messages

Pair = tuple[str, str]            # (English text, other-language text)
Example = dict[str, list[dict[str, str]]]

_CODES = {name: code for code, name in LANG_NAMES.items()}
_PROMPT_RE = re.compile(r"\ATranslate the following text from (\w+) to (\w+)\. "
                        r"Reply with the translation only\.\n\n(.*)\Z", re.DOTALL)


def parse_prompt(content: str) -> tuple[str, str, str]:
    """Inverse of `build_prompt`: returns (src code, tgt code, source text)."""
    match = _PROMPT_RE.match(content)
    if not match or match[1] not in _CODES or match[2] not in _CODES:
        raise ValueError(f"not an M1 translation prompt: {content[:80]!r}")
    src, tgt, text = _CODES[match[1]], _CODES[match[2]], match[3]
    if build_prompt(text, src, tgt) != content:
        raise ValueError(f"prompt does not round-trip: {content[:80]!r}")
    return src, tgt, text


def _single_message_contents(column: pa.ChunkedArray, role: str, name: str) -> list[str]:
    lengths = pc.list_value_length(column)
    if pc.min(lengths).as_py() != 1 or pc.max(lengths).as_py() != 1:
        raise ValueError(f"every {name} must hold exactly one message")
    first = pc.list_element(column, 0)
    roles = pc.unique(pc.struct_field(first, "role")).to_pylist()
    if roles != [role]:
        raise ValueError(f"unexpected {name} roles: {roles}")
    return pc.struct_field(first, "content").to_pylist()


def extract_directed_examples(ds: Dataset) -> list[tuple[str, str, str, str]]:
    """All examples as (src, tgt, source text, target text)."""
    table = ds.with_format("arrow")[:]
    prompts = _single_message_contents(table.column("prompt"), "user", "prompt")
    targets = _single_message_contents(table.column("completion"), "assistant", "completion")
    return [(*parse_prompt(p), t) for p, t in zip(prompts, targets)]


def pairs_by_language_pair(examples: Iterable[tuple[str, str, str, str]]
                           ) -> tuple[dict[str, set[Pair]], dict[str, set[Pair]]]:
    """Pairs per language pair, once from en->X examples and once from X->en examples (reversed)."""
    forward: dict[str, set[Pair]] = {lp: set() for lp in OPUS_PAIRS}
    backward: dict[str, set[Pair]] = {lp: set() for lp in OPUS_PAIRS}
    for src, tgt, source, target in examples:
        if src == "en":
            forward[f"en-{tgt}"].add((source, target))
        elif tgt == "en":
            backward[f"en-{src}"].add((target, source))
        else:
            raise ValueError(f"direction {src}->{tgt} is not from or to English")
    return forward, backward


def sample_pairs(forward: dict[str, set[Pair]], backward: dict[str, set[Pair]],
                 pairs_per_lp: int, seed: int) -> dict[str, list[Pair]]:
    """`pairs_per_lp` pairs per language pair (sorted first, so file order does not matter).

    Every sampled pair must also exist in the source as an X->en example.
    """
    rng = np.random.default_rng(seed)
    chosen: dict[str, list[Pair]] = {}
    for lp in OPUS_PAIRS:
        pool = sorted(forward[lp])
        if len(pool) < pairs_per_lp:
            raise ValueError(f"{lp}: only {len(pool)} pairs, {pairs_per_lp} requested")
        picks = [pool[int(i)] for i in sorted(rng.choice(len(pool), size=pairs_per_lp, replace=False))]
        missing = [p for p in picks if p not in backward[lp]]
        if missing:
            raise ValueError(f"{lp}: {len(missing)} sampled pairs have no X->en example in the source")
        chosen[lp] = picks
    return chosen


def to_example(source: str, target: str, src: str, tgt: str) -> Example:
    """Same format as M1 `prepare_data._format`."""
    return {"prompt": user_messages(source, src, tgt),
            "completion": [{"role": "assistant", "content": target}]}


def expand_and_shuffle(chosen: dict[str, list[Pair]], seed: int) -> list[Example]:
    """Both directions for every pair, then one shuffle (seeded) to mix directions."""
    examples: list[Example] = []
    for lp in OPUS_PAIRS:
        other = lp.split("-")[1]
        for en, x in chosen[lp]:
            examples.append(to_example(en, x, "en", other))
            examples.append(to_example(x, en, other, "en"))
    order = np.random.default_rng(seed).permutation(len(examples))
    return [examples[int(i)] for i in order]


def validate_subset(examples: list[Example], pairs_per_lp: int) -> None:
    """Same number of pairs for every language pair; every pair present in both directions."""
    directed = [(*parse_prompt(ex["prompt"][0]["content"]), ex["completion"][0]["content"])
                for ex in examples]
    forward, backward = pairs_by_language_pair(directed)
    if len(examples) != 2 * len(OPUS_PAIRS) * pairs_per_lp:
        raise ValueError(f"{len(examples)} examples, expected {2 * len(OPUS_PAIRS) * pairs_per_lp}")
    for lp in OPUS_PAIRS:
        if len(forward[lp]) != pairs_per_lp or len(backward[lp]) != pairs_per_lp:
            raise ValueError(f"{lp}: {len(forward[lp])} en->X and {len(backward[lp])} X->en pairs, "
                             f"expected {pairs_per_lp} each")
        if forward[lp] != backward[lp]:
            raise ValueError(f"{lp}: some pairs are not present in both directions")


def build_subset(ds: Dataset, pairs_per_lp: int, seed: int) -> list[Example]:
    forward, backward = pairs_by_language_pair(extract_directed_examples(ds))
    examples = expand_and_shuffle(sample_pairs(forward, backward, pairs_per_lp, seed), seed)
    validate_subset(examples, pairs_per_lp)
    return examples


def write_jsonl(examples: list[Example], path: str | Path) -> str:
    """Write one JSON object per line (UTF-8, LF); return the file's sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(ex, ensure_ascii=False) + "\n" for ex in examples).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
