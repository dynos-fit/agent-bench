"""Temperature classification used by tests."""

from __future__ import annotations


FEVER_THRESHOLD_C = 38.0


def is_fever(celsius: float) -> bool:
    # BUG: strict > means exactly 38.0 is NOT flagged even though it should be.
    return celsius > FEVER_THRESHOLD_C
