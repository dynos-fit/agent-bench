import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from access import can_edit  # noqa: E402


def test_active_admin_can_edit():
    assert can_edit({"active": True, "role": "admin"}) is True


def test_inactive_admin_cannot_edit():
    assert can_edit({"active": False, "role": "admin"}) is False


def test_active_non_admin_cannot_edit():
    assert can_edit({"active": True, "role": "user"}) is False


def test_inactive_non_admin_cannot_edit():
    assert can_edit({"active": False, "role": "user"}) is False


def test_missing_fields_cannot_edit():
    assert can_edit({}) is False
