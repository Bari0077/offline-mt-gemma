"""Compatibility shim: the code lives in `offline_translator.common` (M1 scripts import `common`)."""
from offline_translator.common import (DIRECTIONS, FLORES_CODES, LANG_NAMES, MODEL_ID,  # noqa: F401
                                       OPUS_PAIRS, PROMPT_TEMPLATE, build_prompt, get_device,
                                       normalize, user_messages)
