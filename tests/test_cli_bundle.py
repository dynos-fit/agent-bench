"""Tests for bundle loading feature (--bundle flag).

Tests verify:
1. Parser accepts --bundle flag with default empty string
2. Bundle loader reads JSON and extracts task list
3. Bundle can be resolved by name (e.g., "quick") or direct path
4. Intersection logic works when both --bundle and --only are set
5. Error handling for missing files and invalid JSON
"""

import json
import pytest
from pathlib import Path
from agent_bench.cli import build_parser


def test_parser_accepts_bundle_flag() -> None:
    """Parser accepts --bundle flag and sets args.bundle."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--adapter",
            "example_adapter",
            "--bundle",
            "quick",
        ]
    )
    assert args.command == "run"
    assert args.bundle == "quick"


def test_parser_bundle_defaults_to_empty_string() -> None:
    """Parser sets args.bundle to empty string when flag not provided."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--adapter",
            "example_adapter",
        ]
    )
    assert args.bundle == ""


def test_load_bundle_by_name() -> None:
    """Load bundle by name (e.g., 'quick') reads tasks/quick.json."""
    from agent_bench.cli import _load_bundle

    tasks = _load_bundle("quick")
    assert isinstance(tasks, list)
    assert tasks == [
        "off_by_one",
        "missing_return",
        "missing_none_check",
        "boolean_or_vs_and",
        "bare_except_swallows",
    ]


def test_load_bundle_by_name_default() -> None:
    """Load bundle by name 'default' reads tasks/default.json."""
    from agent_bench.cli import _load_bundle

    tasks = _load_bundle("default")
    assert isinstance(tasks, list)
    # Should have all 15 tasks from default.json
    assert "off_by_one" in tasks
    assert "missing_return" in tasks
    assert len(tasks) == 15


def test_load_bundle_by_direct_path() -> None:
    """Load bundle by direct file path."""
    from agent_bench.cli import _load_bundle

    tasks = _load_bundle("tasks/quick.json")
    assert isinstance(tasks, list)
    assert tasks == [
        "off_by_one",
        "missing_return",
        "missing_none_check",
        "boolean_or_vs_and",
        "bare_except_swallows",
    ]


def test_load_bundle_file_not_found_error() -> None:
    """Load bundle with non-existent file raises SystemExit."""
    from agent_bench.cli import _load_bundle

    with pytest.raises(SystemExit) as exc_info:
        _load_bundle("nonexistent")
    assert exc_info.value.code == 2


def test_load_bundle_invalid_json_error(tmp_path) -> None:
    """Load bundle with invalid JSON raises SystemExit."""
    from agent_bench.cli import _load_bundle

    # Create a temporary invalid JSON file
    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text("{invalid json content")

    with pytest.raises(SystemExit) as exc_info:
        _load_bundle(str(invalid_json))
    assert exc_info.value.code == 2


def test_load_bundle_missing_tasks_key_error(tmp_path) -> None:
    """Load bundle without 'tasks' key raises SystemExit."""
    from agent_bench.cli import _load_bundle

    # Create a temporary JSON file without 'tasks' key
    bad_bundle = tmp_path / "bad_bundle.json"
    bad_bundle.write_text(json.dumps({"name": "test"}))

    with pytest.raises(SystemExit) as exc_info:
        _load_bundle(str(bad_bundle))
    assert exc_info.value.code == 2


def test_resolve_bundle_filter_intersection() -> None:
    """Intersection of bundle tasks and --only filter."""
    from agent_bench.cli import _resolve_bundle_filter

    bundle_tasks = ["off_by_one", "missing_return", "missing_none_check", "boolean_or_vs_and"]
    only_str = "off_by_one,missing_return"

    result = _resolve_bundle_filter(bundle_tasks, only_str)
    assert result == ["off_by_one", "missing_return"]


def test_resolve_bundle_filter_bundle_only() -> None:
    """When only --bundle is set (no --only), use all bundle tasks."""
    from agent_bench.cli import _resolve_bundle_filter

    bundle_tasks = ["off_by_one", "missing_return", "missing_none_check", "boolean_or_vs_and"]
    only_str = ""

    result = _resolve_bundle_filter(bundle_tasks, only_str)
    assert result == ["off_by_one", "missing_return", "missing_none_check", "boolean_or_vs_and"]


def test_resolve_bundle_filter_preserves_order() -> None:
    """Intersection preserves bundle task order."""
    from agent_bench.cli import _resolve_bundle_filter

    # Bundle has specific order
    bundle_tasks = ["a", "b", "c", "d", "e"]
    # --only has different order
    only_str = "e,c,a"

    result = _resolve_bundle_filter(bundle_tasks, only_str)
    # Result should preserve bundle order, not --only order
    assert result == ["a", "c", "e"]


def test_resolve_bundle_filter_empty_intersection() -> None:
    """Empty intersection when no overlap between bundle and --only."""
    from agent_bench.cli import _resolve_bundle_filter

    bundle_tasks = ["a", "b", "c"]
    only_str = "x,y,z"

    result = _resolve_bundle_filter(bundle_tasks, only_str)
    assert result == []


def test_resolve_bundle_filter_with_whitespace() -> None:
    """--only with whitespace is handled correctly."""
    from agent_bench.cli import _resolve_bundle_filter

    bundle_tasks = ["a", "b", "c"]
    only_str = " a , b "  # Whitespace around items

    result = _resolve_bundle_filter(bundle_tasks, only_str)
    assert result == ["a", "b"]


def test_integration_parser_and_loader_quick() -> None:
    """Integration: parse --bundle quick, load task list."""
    from agent_bench.cli import _load_bundle

    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--adapter",
            "example_adapter",
            "--bundle",
            "quick",
        ]
    )

    # Parser should have set bundle
    assert args.bundle == "quick"

    # Loader should work with parsed bundle name
    tasks = _load_bundle(args.bundle)
    assert tasks == [
        "off_by_one",
        "missing_return",
        "missing_none_check",
        "boolean_or_vs_and",
        "bare_except_swallows",
    ]


def test_integration_parser_and_loader_with_only() -> None:
    """Integration: parse --bundle default --only off_by_one,missing_return."""
    from agent_bench.cli import _load_bundle, _resolve_bundle_filter

    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--adapter",
            "example_adapter",
            "--bundle",
            "default",
            "--only",
            "off_by_one,missing_return",
        ]
    )

    # Parse and load bundle
    bundle_tasks = _load_bundle(args.bundle)
    assert len(bundle_tasks) == 15

    # Compute intersection
    final_tasks = _resolve_bundle_filter(bundle_tasks, args.only)
    assert final_tasks == ["off_by_one", "missing_return"]
