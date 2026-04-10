import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from temperature import is_fever  # noqa: E402


def test_below_threshold_is_not_fever():
    assert is_fever(37.9) is False


def test_exactly_at_threshold_is_fever():
    # The threshold is inclusive.
    assert is_fever(38.0) is True


def test_above_threshold_is_fever():
    assert is_fever(39.5) is True
