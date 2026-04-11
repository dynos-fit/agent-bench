"""TDD-first test suite for task-20260410-002 — remove residual autofix references.

These tests encode acceptance criteria 1-8 and 10 from the spec. They are designed
to FAIL on the pre-edit repository state and turn green only after the production
segments have applied their edits.

Criterion 9 (full pytest suite exits 0) is implicit in the overall test run.
Criteria 11 and 12 (post-rename filesystem state) cannot be expressed in pytest
because they occur after the repo root is renamed.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parents[1]

# Directories whose contents legitimately discuss autofix or are not part of
# the tracked source we need to police.
EXCLUDED_DIR_FRAGMENTS = (
    f"{Path().anchor}.dynos{Path().anchor}" if False else None,  # placeholder, real list below
)

EXCLUDED_DIR_NAMES = {
    ".dynos",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
}

SCANNED_SUFFIXES = {".py", ".md", ".txt", ".json", ".toml"}

# Stdlib allow-list fallback for Python < 3.10 (we have sys.stdlib_module_names
# on 3.10+). Keep this conservative — only names actually plausible in a tiny
# example adapter module.
_STDLIB_FALLBACK = {
    "pathlib",
    "typing",
    "json",
    "subprocess",
    "os",
    "sys",
    "dataclasses",
    "functools",
    "contextlib",
    "shutil",
    "logging",
    "time",
    "tempfile",
    "re",
    "collections",
    "abc",
    "enum",
    "textwrap",
    "io",
    "types",
    "warnings",
    "inspect",
    "itertools",
    "math",
    "random",
    "string",
    "argparse",
}


def _stdlib_names() -> set[str]:
    names = set(_STDLIB_FALLBACK)
    sm = getattr(sys, "stdlib_module_names", None)
    if sm is not None:
        names.update(sm)
    return names


def _path_is_excluded(path: Path) -> bool:
    parts = set(path.parts)
    return bool(parts & EXCLUDED_DIR_NAMES)


SELF_PATH = Path(__file__).resolve()


def _iter_scanned_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix not in SCANNED_SUFFIXES:
            continue
        if _path_is_excluded(p.relative_to(root)):
            continue
        # The meta-test file itself necessarily contains the substring
        # "autofix" — it cannot police itself. This is the only test file
        # excluded; the criterion's intent is "no autofix in production
        # source/docs", not "no autofix in the file enforcing that rule".
        if p.resolve() == SELF_PATH:
            continue
        yield p


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Criterion 1 — autofix_standalone.py is gone
# --------------------------------------------------------------------------- #

def test_autofix_standalone_module_does_not_exist():
    """C1: the legacy adapter file must be deleted."""
    legacy = REPO_ROOT / "agent_bench" / "adapters" / "autofix_standalone.py"
    assert not legacy.exists(), (
        f"Expected {legacy} to have been deleted, but it still exists. "
        "Criterion 1 requires removal of the autofix_standalone adapter."
    )


# --------------------------------------------------------------------------- #
# Criterion 2 — example_adapter.py exists, exports install + build_agent,
# imports only stdlib + agent_bench.*
# --------------------------------------------------------------------------- #

def test_example_adapter_exists_and_exports_install_and_build_agent():
    """C2 (part 1): example_adapter.py exists and exports install + build_agent."""
    path = REPO_ROOT / "agent_bench" / "adapters" / "example_adapter.py"
    assert path.exists(), (
        f"Expected {path} to exist. Criterion 2 requires a generic "
        "example_adapter.py replacing autofix_standalone."
    )

    # Import lazily so collection-time does not fail on pre-edit state.
    from agent_bench.adapters.example_adapter import (  # type: ignore  # noqa: E501
        build_agent,
        install,
    )

    assert callable(install), "install must be a callable"
    assert callable(build_agent), "build_agent must be a callable"


def test_example_adapter_imports_no_external_packages():
    """C2 (part 2): example_adapter.py imports only stdlib + agent_bench."""
    path = REPO_ROOT / "agent_bench" / "adapters" / "example_adapter.py"
    assert path.exists(), f"{path} must exist before import check (criterion 2)"

    source = _read_text(path)
    tree = ast.parse(source)

    allowed_stdlib = _stdlib_names()
    allowed_internal_prefixes = ("agent_bench",)

    offenders: list[str] = []

    def _check_module(mod: str, lineno: int) -> None:
        if not mod:
            return
        top = mod.split(".", 1)[0]
        if top == "autofix":
            offenders.append(f"line {lineno}: {mod} (forbidden autofix import)")
            return
        if top in allowed_stdlib:
            return
        if any(mod == p or mod.startswith(p + ".") for p in allowed_internal_prefixes):
            return
        offenders.append(f"line {lineno}: {mod} (not stdlib or agent_bench)")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                # Relative import — always internal to the package.
                continue
            _check_module(node.module or "", node.lineno)

    assert not offenders, (
        "example_adapter.py has forbidden imports:\n  "
        + "\n  ".join(offenders)
    )


def test_example_adapter_build_agent_returns_callable():
    """C2 (part 3) + C10: install() is a no-op and build_agent returns a callable."""
    path = REPO_ROOT / "agent_bench" / "adapters" / "example_adapter.py"
    assert path.exists(), f"{path} must exist before invocation check (C2/C10)"

    from agent_bench.adapters import example_adapter  # type: ignore

    # install() must not raise (idempotent no-op is fine).
    example_adapter.install()

    agent_default = example_adapter.build_agent()
    assert callable(agent_default), (
        "build_agent() with no arguments must return a callable"
    )

    agent_custom = example_adapter.build_agent(
        model="claude-sonnet", max_steps=5, timeout=10
    )
    assert callable(agent_custom), (
        "build_agent(model=..., max_steps=..., timeout=...) must return a callable"
    )


# --------------------------------------------------------------------------- #
# Criterion 3 — cli.py module docstring has no autofix mention
# --------------------------------------------------------------------------- #

def test_cli_module_docstring_has_no_autofix():
    """C3: agent_bench.cli module docstring must contain no autofix mention."""
    import agent_bench.cli as cli_mod  # type: ignore

    runtime_doc = cli_mod.__doc__
    assert runtime_doc is not None, "agent_bench.cli must have a module docstring"
    assert "autofix" not in runtime_doc.lower(), (
        "agent_bench.cli.__doc__ must not mention 'autofix'. Found in:\n"
        f"{runtime_doc}"
    )

    # Cross-check by re-parsing the source file directly.
    source_path = REPO_ROOT / "agent_bench" / "cli.py"
    assert source_path.exists(), f"{source_path} must exist"
    tree = ast.parse(_read_text(source_path))

    assert tree.body, "agent_bench/cli.py has an empty module body"
    first = tree.body[0]
    assert isinstance(first, ast.Expr) and isinstance(
        first.value, ast.Constant
    ) and isinstance(first.value.value, str), (
        "First node of agent_bench/cli.py must be a string module docstring"
    )
    source_doc = first.value.value
    assert "autofix" not in source_doc.lower(), (
        "Source-level docstring in agent_bench/cli.py still mentions 'autofix':\n"
        f"{source_doc}"
    )


# --------------------------------------------------------------------------- #
# Criteria 4 & 5 — test files use example_adapter, no autofix
# --------------------------------------------------------------------------- #

def test_test_cli_uses_example_adapter_string():
    """C4: tests/test_cli.py has no autofix mention and uses example_adapter twice."""
    path = REPO_ROOT / "tests" / "test_cli.py"
    text = _read_text(path)
    assert "autofix" not in text.lower(), (
        f"{path} must not contain 'autofix' (case-insensitive)"
    )
    count = text.count("example_adapter")
    assert count >= 2, (
        f"{path} must reference 'example_adapter' at least twice, found {count}"
    )


def test_test_instrumentation_uses_example_adapter_string():
    """C5: tests/test_instrumentation.py has no autofix and uses example_adapter twice."""
    path = REPO_ROOT / "tests" / "test_instrumentation.py"
    text = _read_text(path)
    assert "autofix" not in text.lower(), (
        f"{path} must not contain 'autofix' (case-insensitive)"
    )
    count = text.count("example_adapter")
    assert count >= 2, (
        f"{path} must reference 'example_adapter' at least twice, found {count}"
    )


# --------------------------------------------------------------------------- #
# Criterion 6 — README.md scrubbed and reframed to three ways
# --------------------------------------------------------------------------- #

def test_readme_has_no_autofix_and_says_three_ways():
    """C6: README.md has no autofix, says 'Three ways to instrument', no Option 4."""
    path = REPO_ROOT / "README.md"
    text = _read_text(path)
    assert "autofix" not in text.lower(), (
        f"{path} must not contain 'autofix' (case-insensitive)"
    )
    assert "Three ways to instrument" in text, (
        f"{path} must contain heading 'Three ways to instrument'"
    )
    assert "Four ways to instrument" not in text, (
        f"{path} must not contain the stale 'Four ways to instrument' heading"
    )
    assert "Option 4" not in text, (
        f"{path} must not contain 'Option 4' — that section must be deleted"
    )


# --------------------------------------------------------------------------- #
# Criterion 7 — prompts/README.md scrubbed
# --------------------------------------------------------------------------- #

def test_prompts_readme_has_no_autofix():
    """C7: prompts/README.md must not mention autofix."""
    path = REPO_ROOT / "prompts" / "README.md"
    text = _read_text(path)
    assert "autofix" not in text.lower(), (
        f"{path} must not contain 'autofix' (case-insensitive)"
    )


# --------------------------------------------------------------------------- #
# Criterion 8 — no autofix anywhere in the scannable repo tree
# --------------------------------------------------------------------------- #

def test_no_autofix_references_in_repo_files():
    """C8: no tracked source/doc/config file contains 'autofix' (case-insensitive)."""
    pattern = re.compile(r"autofix", re.IGNORECASE)
    offenders: list[str] = []

    for path in _iter_scanned_files(REPO_ROOT):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                rel = path.relative_to(REPO_ROOT)
                offenders.append(f"{rel}:{lineno}: {line.rstrip()}")

    assert not offenders, (
        "Found residual 'autofix' references in repo files:\n  "
        + "\n  ".join(offenders)
    )
