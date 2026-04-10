import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from config import get_setting  # noqa: E402


def test_override_wins():
    assert get_setting("timeout_sec", {"timeout_sec": 10}) == 10


def test_missing_key_falls_back_to_default():
    assert get_setting("timeout_sec", {}) == 30


def test_unknown_key_in_overrides_does_not_affect_lookup():
    assert get_setting("retries", {"unrelated": 99}) == 3


def test_pool_size_default():
    assert get_setting("pool_size", {}) == 8
