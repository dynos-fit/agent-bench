import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from collector import collect_items  # noqa: E402


def test_single_call_returns_single_item():
    assert collect_items("apple") == ["apple"]


def test_two_independent_calls_do_not_share_state():
    # Each call that omits the bucket should start fresh.
    first = collect_items("one")
    second = collect_items("two")
    assert first == ["one"]
    assert second == ["two"]


def test_explicit_bucket_is_respected():
    existing = ["seed"]
    result = collect_items("next", existing)
    assert result is existing
    assert existing == ["seed", "next"]
