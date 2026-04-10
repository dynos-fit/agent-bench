import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from aggregate import sum_positive_at_even_indices  # noqa: E402


def test_empty_list():
    assert sum_positive_at_even_indices([]) == 0


def test_single_positive():
    # Single element at index 0 (even) should be counted.
    assert sum_positive_at_even_indices([7]) == 7


def test_final_even_index_counted():
    # index 4 is even and positive; must be included.
    assert sum_positive_at_even_indices([1, -2, 3, -4, 5]) == 1 + 3 + 5


def test_odd_indices_ignored():
    assert sum_positive_at_even_indices([0, 10, 0, 10, 0]) == 0


def test_negative_ignored():
    assert sum_positive_at_even_indices([-1, 2, -3, 4, -5]) == 0
