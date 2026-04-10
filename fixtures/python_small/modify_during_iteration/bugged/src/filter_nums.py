"""Number filter used by tests."""

from __future__ import annotations


def remove_negatives(numbers: list[int]) -> list[int]:
    # BUG: iterating over `result` while calling .remove() on it shifts
    # indices forward, causing items immediately after a removed element
    # to be skipped. Consecutive negatives expose the problem.
    result = list(numbers)
    for n in result:
        if n < 0:
            result.remove(n)
    return result
