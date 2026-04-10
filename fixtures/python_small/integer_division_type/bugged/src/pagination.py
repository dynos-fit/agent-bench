"""Pagination helpers used by tests."""

from __future__ import annotations


def pages_needed(total_items: int, per_page: int) -> int:
    if per_page <= 0:
        raise ValueError("per_page must be positive")
    if total_items <= 0:
        return 0
    # BUG: / is true division and returns a float. The return type annotation
    # says int and callers downstream do isinstance checks that fail here.
    return (total_items + per_page - 1) / per_page
