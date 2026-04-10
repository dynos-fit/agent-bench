import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from user import format_user, greet  # noqa: E402


def test_format_user():
    assert format_user({"username": "alice"}) == "alice@example.com"


def test_format_user_different_name():
    assert format_user({"username": "bob"}) == "bob@example.com"


def test_greet_still_works():
    # Sanity check: greet() already uses the correct key.
    assert greet({"username": "alice"}) == "Hi alice!"
