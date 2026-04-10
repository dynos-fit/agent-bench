"""Score classifier used by tests."""

from __future__ import annotations


def classify_score(score: int) -> str:
    if score < 0 or score > 100:
        raise ValueError("score must be between 0 and 100")
    # BUG: the top branch sets a local variable but forgets to return it,
    # so calls with score >= 90 return None instead of "A".
    if score >= 90:
        grade = "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    else:
        return "F"
