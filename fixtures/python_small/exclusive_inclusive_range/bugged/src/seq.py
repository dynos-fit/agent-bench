"""Sequence helpers used by tests."""

from __future__ import annotations


def inclusive_range(start: int, end: int) -> list[int]:
    """Return [start, start+1, ..., end] (both endpoints included)."""
    if end < start:
        return []
    # BUG: range(start, end) stops one short of `end`. The contract requires
    # the end value to be present in the returned list.
    return list(range(start, end))
