import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from geometry import rectangle_area, triangle_area  # noqa: E402


def test_triangle_area_basic():
    assert triangle_area(4, 6) == 12.0


def test_triangle_area_unit():
    assert triangle_area(1, 1) == 0.5


def test_triangle_area_zero():
    assert triangle_area(0, 10) == 0.0


def test_rectangle_area_still_works():
    assert rectangle_area(4, 6) == 24.0
