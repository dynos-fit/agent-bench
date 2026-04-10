"""Callback factory used by tests."""

from __future__ import annotations

from typing import Callable


def make_handlers(actions: list[str]) -> list[Callable[[], str]]:
    handlers: list[Callable[[], str]] = []
    for action in actions:
        # BUG: the lambda captures `action` by reference. By the time any
        # handler is called, the loop has finished and `action` holds the
        # last element, so every handler returns the same value.
        handlers.append(lambda: action)
    return handlers
