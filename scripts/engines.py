"""Compatibility shim: the code lives in `offline_translator.engines` (M1 scripts import `engines`)."""
from offline_translator.engines import Engine, GemmaEngine, MarianEngine, chat_prompt  # noqa: F401
