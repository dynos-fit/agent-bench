"""Access policy used by tests.

Policy: a user may edit if and only if the user is active AND has the
admin role. Both conditions are required.
"""

from __future__ import annotations


def can_edit(user: dict) -> bool:
    # BUG: uses `or` which grants edit rights to inactive admins and
    # to active non-admins. Should be `and`.
    return user.get("active", False) or user.get("role") == "admin"
