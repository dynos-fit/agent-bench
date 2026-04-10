import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from profile import initials  # noqa: E402


def test_none_returns_empty():
    assert initials(None) == ""


def test_empty_string_returns_empty():
    assert initials("") == ""


def test_single_word():
    assert initials("alice") == "A"


def test_multi_word():
    assert initials("ada lovelace") == "AL"


def test_extra_whitespace():
    assert initials("  ada   lovelace  ") == "AL"
