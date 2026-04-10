"""Token counting. Tries tiktoken first, falls back to a char/4 estimate.

The benchmark deliberately accepts *any* tokenizer as an approximation because
its job is to measure *relative* efficiency of agent loops, not to quote an
exact Anthropic or OpenAI bill. The tokenizer used is recorded on every event
so users can decide how much to trust absolute numbers.

To get better accuracy, install tiktoken:

    pip install tiktoken
"""

from __future__ import annotations

from typing import Callable


_encoder_cache: dict[str, Callable[[str], int]] = {}


def _build_counter(model_hint: str) -> tuple[Callable[[str], int], str]:
    try:
        import tiktoken  # type: ignore
    except Exception:
        return _char_quarter_counter, "char_quarter"

    try:
        encoding = tiktoken.encoding_for_model(model_hint)
        return (lambda s, enc=encoding: len(enc.encode(s or ""))), f"tiktoken:{encoding.name}"
    except Exception:
        pass

    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return (lambda s, enc=encoding: len(enc.encode(s or ""))), "tiktoken:cl100k_base"
    except Exception:
        return _char_quarter_counter, "char_quarter"


def _char_quarter_counter(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def get_counter(model_hint: str = "") -> tuple[Callable[[str], int], str]:
    """Return (counter, tokenizer_name) for a model hint.

    Caches per-model_hint so tiktoken is not re-imported per call.
    """
    if model_hint not in _encoder_cache:
        counter, name = _build_counter(model_hint)
        _encoder_cache[model_hint] = counter
        _encoder_cache[f"{model_hint}__name__"] = name  # type: ignore
    counter = _encoder_cache[model_hint]
    name = _encoder_cache.get(f"{model_hint}__name__", "char_quarter")  # type: ignore
    return counter, name  # type: ignore


def count_tokens(text: str, *, model_hint: str = "") -> tuple[int, str]:
    counter, name = get_counter(model_hint)
    return counter(text or ""), name
