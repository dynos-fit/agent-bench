import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pagination import pages_needed  # noqa: E402


def test_exact_division_returns_int():
    result = pages_needed(30, 10)
    assert result == 3
    # isinstance(4.0, int) is False, so this catches the true-division bug.
    assert isinstance(result, int)


def test_with_remainder_rounds_up():
    result = pages_needed(31, 10)
    assert result == 4
    assert isinstance(result, int)


def test_zero_items():
    assert pages_needed(0, 10) == 0


def test_invalid_per_page():
    with pytest.raises(ValueError):
        pages_needed(100, 0)
