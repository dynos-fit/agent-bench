"""Geometry helpers used by tests."""

from __future__ import annotations


def rectangle_area(width: float, height: float) -> float:
    return width * height


def triangle_area(base: float, height: float) -> float:
    # BUG: a triangle's area is (base * height) / 2. The /2 factor was
    # dropped at some point, so the function now returns the area of the
    # bounding rectangle, overstating the triangle's size by exactly 2x.
    return base * height
