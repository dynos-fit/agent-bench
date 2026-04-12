"""Protocol helpers for tool-call categorization and inspection/verification gates.

Provides lightweight primitives that adapters can import to enforce
"inspection before finish" or "verification before finish" policies
without depending on session, runner, or events modules.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List


class ToolCategory(Enum):
    """Category of a tool call used by protocol gate functions."""

    inspection = "inspection"
    edit = "edit"
    verification = "verification"


def categorize_tool(name: str, categories_map: Dict[str, ToolCategory]) -> ToolCategory:
    """Look up *name* in *categories_map* and return its ``ToolCategory``.

    Raises ``KeyError`` when the tool name is not present in the map.
    """
    return categories_map[name]


def require_inspection(
    tool_calls: List[dict],
    categories_map: Dict[str, ToolCategory] = None,
) -> bool:
    """Return ``True`` if none of the *tool_calls* are categorized as inspection.

    When the result is ``True`` the caller should request an inspection
    step before allowing the agent to finish.  An empty *tool_calls* list
    always returns ``True`` (inspection is still needed).
    """
    if categories_map is None:
        categories_map = {}
    for call in tool_calls:
        name = call.get("name", "")
        category = categories_map.get(name)
        if category is ToolCategory.inspection:
            return False
    return True


def require_verification(
    tool_calls: List[dict],
    categories_map: Dict[str, ToolCategory] = None,
) -> bool:
    """Return ``True`` if none of the *tool_calls* are categorized as verification.

    When the result is ``True`` the caller should request a verification
    step before allowing the agent to finish.  An empty *tool_calls* list
    always returns ``True`` (verification is still needed).
    """
    if categories_map is None:
        categories_map = {}
    for call in tool_calls:
        name = call.get("name", "")
        category = categories_map.get(name)
        if category is ToolCategory.verification:
            return False
    return True
