import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from seq import inclusive_range  # noqa: E402


def test_basic_inclusive():
    assert inclusive_range(1, 5) == [1, 2, 3, 4, 5]


def test_single_point():
    assert inclusive_range(3, 3) == [3]


def test_start_zero():
    assert inclusive_range(0, 2) == [0, 1, 2]


def test_reversed_empty():
    assert inclusive_range(5, 1) == []
