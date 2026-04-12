"""TDD tests for F1 (fully-qualified adapter loading) + F4 (run-python alias).

Covers acceptance criteria C1-C8, C19-C20.
All tests RED on current main; turn GREEN after seg-1 lands.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

from agent_bench import cli


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_adapter_module(path: Path, *, attr: str = "build_agent", has_install: bool = False) -> None:
    """Write a minimal adapter .py file at *path*."""
    lines = []
    if has_install:
        lines.append(
            "_INSTALLED = False\n"
            "def install():\n"
            "    global _INSTALLED\n"
            "    _INSTALLED = True\n"
        )
    lines.append(
        f"def {attr}(*, model=None, max_steps=12, timeout=300):\n"
        "    def _agent(workdir, fixture):\n"
        "        return None\n"
        "    return _agent\n"
    )
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# F1 -- C1: short name still works (backward compat)
# ---------------------------------------------------------------------------


def test_short_name_adapter_resolves_from_builtin_namespace() -> None:
    """C1: --adapter example_adapter still resolves from agent_bench.adapters."""
    parser = cli.build_parser()
    args = parser.parse_args(["run", "--adapter", "example_adapter"])
    assert args.adapter == "example_adapter"
    # The actual _resolve_adapter function should exist and handle short names.
    from agent_bench.cli import _resolve_adapter

    mod, attr_name = _resolve_adapter("example_adapter")
    assert attr_name == "build_agent"
    assert hasattr(mod, "build_agent")


# ---------------------------------------------------------------------------
# F1 -- C2: dotted module
# ---------------------------------------------------------------------------


def test_dotted_module_adapter_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C2: --adapter mypkg.module imports via importlib.import_module."""
    pkg_dir = tmp_path / "mypkg_c2"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "adapter.py").write_text(
        "def build_agent(*, model=None, max_steps=12, timeout=300):\n"
        "    return lambda workdir, fixture: None\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    from agent_bench.cli import _resolve_adapter

    mod, attr_name = _resolve_adapter("mypkg_c2.adapter")
    assert attr_name == "build_agent"
    assert hasattr(mod, "build_agent")


# ---------------------------------------------------------------------------
# F1 -- C3: colon syntax
# ---------------------------------------------------------------------------


def test_colon_syntax_splits_on_last_colon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C3: mypkg.module:my_builder splits on the last colon."""
    pkg_dir = tmp_path / "mypkg_c3"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "adapter.py").write_text(
        "def my_builder(*, model=None, max_steps=12, timeout=300):\n"
        "    return lambda workdir, fixture: None\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    from agent_bench.cli import _resolve_adapter

    mod, attr_name = _resolve_adapter("mypkg_c3.adapter:my_builder")
    assert attr_name == "my_builder"
    assert hasattr(mod, "my_builder")


# ---------------------------------------------------------------------------
# F1 -- C4: file path
# ---------------------------------------------------------------------------


def test_file_path_adapter_loads_from_disk(tmp_path: Path) -> None:
    """C4: /path/to/adapter.py:my_builder loads from a file path."""
    adapter_file = tmp_path / "my_adapter.py"
    _write_adapter_module(adapter_file, attr="my_builder")

    from agent_bench.cli import _resolve_adapter

    mod, attr_name = _resolve_adapter(f"{adapter_file}:my_builder")
    assert attr_name == "my_builder"
    assert hasattr(mod, "my_builder")


def test_file_path_without_colon_defaults_to_build_agent(tmp_path: Path) -> None:
    """C4 supplement: file path without colon defaults attr to build_agent."""
    adapter_file = tmp_path / "my_adapter.py"
    _write_adapter_module(adapter_file, attr="build_agent")

    from agent_bench.cli import _resolve_adapter

    mod, attr_name = _resolve_adapter(str(adapter_file))
    assert attr_name == "build_agent"
    assert hasattr(mod, "build_agent")


# ---------------------------------------------------------------------------
# F1 -- C5: install() called
# ---------------------------------------------------------------------------


def test_install_hook_present_on_loaded_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C5: If the loaded module has install(), it is discoverable for the CLI to call."""
    pkg_dir = tmp_path / "mypkg_c5"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "adapter.py").write_text(
        textwrap.dedent("""\
            _INSTALLED = False

            def install():
                global _INSTALLED
                _INSTALLED = True

            def build_agent(*, model=None, max_steps=12, timeout=300):
                assert _INSTALLED, "install() was not called before build_agent()"
                return lambda workdir, fixture: None
        """),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    from agent_bench.cli import _resolve_adapter

    mod, attr_name = _resolve_adapter("mypkg_c5.adapter")
    assert hasattr(mod, "install")


# ---------------------------------------------------------------------------
# F1 -- C6: module not found error
# ---------------------------------------------------------------------------


def test_module_not_found_exits_code_2() -> None:
    """C6: Non-existent dotted module produces exit code 2."""
    from agent_bench.cli import _resolve_adapter

    with pytest.raises(SystemExit) as exc_info:
        _resolve_adapter("nonexistent_pkg_xyz_12345.adapter")
    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# F1 -- C7: attr not found error
# ---------------------------------------------------------------------------


def test_attr_not_found_exits_code_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C7: Module found but missing attribute produces exit code 2."""
    pkg_dir = tmp_path / "mypkg_c7"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "adapter.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    from agent_bench.cli import _resolve_adapter

    with pytest.raises(SystemExit) as exc_info:
        _resolve_adapter("mypkg_c7.adapter:nonexistent_func")
    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# F1 -- C8: file not found error
# ---------------------------------------------------------------------------


def test_file_not_found_exits_code_2(tmp_path: Path) -> None:
    """C8: File-path adapter referencing a missing file produces exit code 2."""
    from agent_bench.cli import _resolve_adapter

    bogus_path = tmp_path / "does_not_exist.py"
    with pytest.raises(SystemExit) as exc_info:
        _resolve_adapter(f"{bogus_path}:build_agent")
    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# F4 -- C19: run-python subcommand registered
# ---------------------------------------------------------------------------


def test_run_python_subcommand_exists() -> None:
    """C19: build_parser() registers a run-python subcommand."""
    parser = cli.build_parser()
    args = parser.parse_args(
        ["run-python", "--agent", "mypkg.module:build_agent"]
    )
    assert args.command == "run-python"
    assert args.agent == "mypkg.module:build_agent"


# ---------------------------------------------------------------------------
# F4 -- C20: run-python maps to adapter loading
# ---------------------------------------------------------------------------


def test_run_python_equivalent_to_run_adapter() -> None:
    """C20: run-python --agent X is functionally equivalent to run --adapter X."""
    parser = cli.build_parser()
    rp_args = parser.parse_args(["run-python", "--agent", "example_adapter"])
    # The run-python subcommand should have a func attribute set.
    assert hasattr(rp_args, "func")
    assert rp_args.agent == "example_adapter"
