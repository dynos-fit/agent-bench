"""Configuration lookup used by tests."""

from __future__ import annotations


_DEFAULTS: dict[str, int] = {
    "timeout_sec": 30,
    "retries": 3,
    "pool_size": 8,
}


def get_setting(key: str, overrides: dict[str, int]) -> int:
    # BUG: when `key` is missing from overrides, this raises KeyError instead
    # of falling back to _DEFAULTS[key] as the documented behavior requires.
    return overrides[key]
