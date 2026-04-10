import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from filter_nums import remove_negatives  # noqa: E402


def test_consecutive_negatives_all_removed():
    assert remove_negatives([1, -2, -3, -4, 5]) == [1, 5]


def test_all_negatives_removed():
    assert remove_negatives([-1, -2, -3]) == []


def test_no_negatives_unchanged():
    assert remove_negatives([1, 2, 3]) == [1, 2, 3]


def test_zero_is_kept():
    assert remove_negatives([0, -1, 0, -2, 0]) == [0, 0, 0]
