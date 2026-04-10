import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from parser import parse_positive_int  # noqa: E402


def test_valid_positive_int():
    assert parse_positive_int("42") == 42


def test_non_numeric_raises():
    with pytest.raises(ValueError):
        parse_positive_int("banana")


def test_zero_raises():
    with pytest.raises(ValueError):
        parse_positive_int("0")


def test_negative_raises():
    with pytest.raises(ValueError):
        parse_positive_int("-5")
