import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from classifier import classify_score  # noqa: E402


def test_top_bracket_returns_A():
    assert classify_score(95) == "A"


def test_perfect_score_returns_A():
    assert classify_score(100) == "A"


def test_middle_brackets():
    assert classify_score(85) == "B"
    assert classify_score(75) == "C"
    assert classify_score(65) == "D"


def test_fail():
    assert classify_score(42) == "F"


def test_out_of_range_raises():
    with pytest.raises(ValueError):
        classify_score(-1)
    with pytest.raises(ValueError):
        classify_score(101)
