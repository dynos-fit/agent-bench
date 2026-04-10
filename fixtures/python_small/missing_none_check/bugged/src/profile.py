"""Profile helpers used by tests."""

from __future__ import annotations


def initials(name: str | None) -> str:
    """Return uppercase initials for a name, or the empty string if None."""
    # BUG: no guard for None. Calling .split() on None raises AttributeError.
    return "".join(part[0].upper() for part in name.split() if part)
