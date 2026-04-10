"""Item collector used by tests."""

from __future__ import annotations


def collect_items(new_item: str, bucket: list[str] = []) -> list[str]:
    # BUG: `bucket=[]` is evaluated once at function definition. Every call
    # that omits `bucket` shares the same list, so previous items leak in.
    bucket.append(new_item)
    return bucket
