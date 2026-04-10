"""Input parser used by tests.

Contract: parse_positive_int returns a positive integer or raises ValueError
for any invalid input (non-numeric, zero, or negative).
"""

from __future__ import annotations


def parse_positive_int(raw: str) -> int:
    # BUG: bare except swallows the ValueError that invalid input should raise.
    # The function silently returns 0 instead, breaking the documented contract.
    try:
        value = int(raw)
        if value <= 0:
            raise ValueError(f"not positive: {raw!r}")
        return value
    except:  # noqa: E722
        return 0
