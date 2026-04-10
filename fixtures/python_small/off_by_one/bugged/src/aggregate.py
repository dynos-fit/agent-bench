"""Aggregate helpers used by the tests."""

from __future__ import annotations


def sum_positive_at_even_indices(values: list[int]) -> int:
    total = 0
    # BUG: range(len(values) - 1) drops the final element.
    for i in range(len(values) - 1):
        if i % 2 == 0 and values[i] > 0:
            total += values[i]
    return total
