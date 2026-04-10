"""User formatting used by tests."""

from __future__ import annotations


def format_user(user: dict) -> str:
    # BUG: the key should be "username" (as the tests and the docstring
    # indicate) but a typo here reads "user_name" which doesn't exist in
    # the incoming records.
    return f"{user['user_name']}@example.com"


def greet(user: dict) -> str:
    return f"Hi {user['username']}!"
