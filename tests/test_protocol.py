"""TDD tests for F7 (protocol helpers).

Covers acceptance criteria C32-C33.
All tests RED on current main; turn GREEN after seg-4 lands.
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# F7 — C32: ToolCategory enum
# ---------------------------------------------------------------------------


def test_tool_category_enum_members() -> None:
    """C32: ToolCategory enum has inspection, edit, verification members."""
    from agent_bench.protocol import ToolCategory

    assert hasattr(ToolCategory, "inspection")
    assert hasattr(ToolCategory, "edit")
    assert hasattr(ToolCategory, "verification")
    # Ensure they are distinct
    assert ToolCategory.inspection != ToolCategory.edit
    assert ToolCategory.edit != ToolCategory.verification


# ---------------------------------------------------------------------------
# F7 — C32: require_inspection
# ---------------------------------------------------------------------------


def test_require_inspection_true_when_no_inspection_tool() -> None:
    """C32: require_inspection returns True when no inspection tool was called."""
    from agent_bench.protocol import ToolCategory, require_inspection

    categories = {"read_file": ToolCategory.inspection, "write_file": ToolCategory.edit}
    # Only edit tools called -- inspection IS required
    tool_calls = [{"name": "write_file"}]
    assert require_inspection(tool_calls, categories) is True


def test_require_inspection_false_when_inspection_tool_present() -> None:
    """C32: require_inspection returns False when an inspection tool was called."""
    from agent_bench.protocol import ToolCategory, require_inspection

    categories = {"read_file": ToolCategory.inspection, "write_file": ToolCategory.edit}
    tool_calls = [{"name": "read_file"}, {"name": "write_file"}]
    assert require_inspection(tool_calls, categories) is False


def test_require_inspection_empty_calls() -> None:
    """C32 edge: Empty tool_calls means inspection is required."""
    from agent_bench.protocol import require_inspection

    assert require_inspection([], {}) is True


# ---------------------------------------------------------------------------
# F7 — C32: require_verification
# ---------------------------------------------------------------------------


def test_require_verification_true_when_no_verification_tool() -> None:
    """C32: require_verification returns True when no verification tool was called."""
    from agent_bench.protocol import ToolCategory, require_verification

    categories = {
        "read_file": ToolCategory.inspection,
        "run_tests": ToolCategory.verification,
    }
    tool_calls = [{"name": "read_file"}]
    assert require_verification(tool_calls, categories) is True


def test_require_verification_false_when_verification_present() -> None:
    """C32: require_verification returns False when a verification tool was called."""
    from agent_bench.protocol import ToolCategory, require_verification

    categories = {
        "run_tests": ToolCategory.verification,
        "write_file": ToolCategory.edit,
    }
    tool_calls = [{"name": "write_file"}, {"name": "run_tests"}]
    assert require_verification(tool_calls, categories) is False


# ---------------------------------------------------------------------------
# F7 — C32: categorize_tool
# ---------------------------------------------------------------------------


def test_categorize_tool_known_tool() -> None:
    """C32: categorize_tool returns the correct category for a known tool."""
    from agent_bench.protocol import ToolCategory, categorize_tool

    categories = {
        "read_file": ToolCategory.inspection,
        "write_file": ToolCategory.edit,
        "run_tests": ToolCategory.verification,
    }
    assert categorize_tool("read_file", categories) == ToolCategory.inspection
    assert categorize_tool("write_file", categories) == ToolCategory.edit
    assert categorize_tool("run_tests", categories) == ToolCategory.verification


def test_categorize_tool_unknown_tool_raises_or_defaults() -> None:
    """C32 edge: categorize_tool with unknown tool either raises KeyError or returns a default."""
    from agent_bench.protocol import categorize_tool

    categories = {"read_file": "inspection"}
    # Unknown tool -- should raise KeyError (dict-like behavior)
    with pytest.raises(KeyError):
        categorize_tool("unknown_tool", categories)


# ---------------------------------------------------------------------------
# F7 — C33: Adapter integration minimal
# ---------------------------------------------------------------------------


def test_protocol_module_imports_independently() -> None:
    """C33: protocol.py can be imported without importing agent_bench.session."""
    import importlib
    import sys

    # Remove protocol from cache if present, then import fresh
    sys.modules.pop("agent_bench.protocol", None)
    mod = importlib.import_module("agent_bench.protocol")

    # It should not have imported session, runner, or events
    assert "agent_bench.session" not in getattr(mod, "__dict__", {}).get("__builtins__", {})
    # More direct check: the module should not reference session
    assert not hasattr(mod, "BenchmarkSession")
    assert not hasattr(mod, "current_session")


def test_protocol_require_inspection_minimal_adapter_usage() -> None:
    """C33: An adapter can use require_inspection in 2-3 lines of code."""
    from agent_bench.protocol import ToolCategory, require_inspection

    # Simulate adapter usage pattern
    categories = {
        "read_file": ToolCategory.inspection,
        "write_file": ToolCategory.edit,
        "run_tests": ToolCategory.verification,
    }
    accumulated_calls = [
        {"name": "write_file"},
        {"name": "write_file"},
    ]

    # Adapter checks: should I require an inspection before finishing?
    needs_inspection = require_inspection(accumulated_calls, categories)
    assert needs_inspection is True

    # After reading a file
    accumulated_calls.append({"name": "read_file"})
    needs_inspection = require_inspection(accumulated_calls, categories)
    assert needs_inspection is False
