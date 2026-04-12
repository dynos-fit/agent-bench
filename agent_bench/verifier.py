"""Verification: did the fix work, and did it stay in scope?

The verifier is intentionally narrow:

1. Run the fixture's test_command inside the working directory. Non-zero exit
   means the fix didn't solve the problem.
2. Diff the working directory against the original bugged/ tree to list
   touched files plus add/remove line counts.
3. Check that every touched file is inside ``allowed_files`` (or not inside
   ``forbidden_files``) from the fixture's scope.

No LLM-based judgment. No fuzzy diff matching. Tests are the ground truth;
scope is a regex/prefix check.
"""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TestOutcome:
    passed: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclass
class ScopeResult:
    files_touched: list[str] = field(default_factory=list)
    diff_added: int = 0
    diff_removed: int = 0
    violations: list[str] = field(default_factory=list)


def run_tests(workdir: Path, command: list[str], *, timeout: int = 120) -> TestOutcome:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            cwd=str(workdir),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return TestOutcome(
            passed=False,
            returncode=124,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=f"timeout after {timeout}s",
        )
    except FileNotFoundError as exc:
        return TestOutcome(passed=False, returncode=127, stderr=str(exc))
    return TestOutcome(
        passed=result.returncode == 0,
        returncode=result.returncode,
        stdout=result.stdout or "",
        stderr=result.stderr or "",
    )


def run_verification_steps(
    workdir: Path,
    steps: list[dict[str, Any]],
    timeout: int = 120,
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Run verification steps in order; stop on first failure.

    Returns ``(all_passed, failure_name, results)`` where *results* is a list
    of dicts with keys ``name``, ``passed``, ``returncode``, ``stdout``,
    ``stderr``.  Only steps that actually ran are included.
    """
    results: list[dict[str, Any]] = []
    for step in steps:
        name = step.get("name", "unnamed")
        command = step.get("command", [])
        if isinstance(command, str):
            command = shlex.split(command)
        outcome = run_tests(workdir, command, timeout=timeout)
        results.append({
            "name": name,
            "passed": outcome.passed,
            "returncode": outcome.returncode,
            "stdout": outcome.stdout,
            "stderr": outcome.stderr,
        })
        if not outcome.passed:
            return False, name, results
    return True, "", results


def _walk_files(root: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        # Skip obvious noise.
        if rel.startswith((".git/", "__pycache__/", ".pytest_cache/")):
            continue
        if "/__pycache__/" in rel or rel.endswith(".pyc"):
            continue
        try:
            out[rel] = path.read_bytes()
        except OSError:
            continue
    return out


def _count_line_diff(before: bytes, after: bytes) -> tuple[int, int]:
    b_lines = before.decode("utf-8", errors="replace").splitlines()
    a_lines = after.decode("utf-8", errors="replace").splitlines()
    import difflib

    added = 0
    removed = 0
    for line in difflib.ndiff(b_lines, a_lines):
        if line.startswith("+ "):
            added += 1
        elif line.startswith("- "):
            removed += 1
    return added, removed


def compute_scope_result(
    workdir: Path,
    baseline_dir: Path,
    *,
    allowed_files: list[str],
    forbidden_files: list[str],
) -> ScopeResult:
    before = _walk_files(baseline_dir)
    after = _walk_files(workdir)
    touched: list[str] = []
    added_total = 0
    removed_total = 0
    for rel, after_bytes in after.items():
        before_bytes = before.get(rel)
        if before_bytes == after_bytes:
            continue
        touched.append(rel)
        a, r = _count_line_diff(before_bytes or b"", after_bytes)
        added_total += a
        removed_total += r
    for rel in before:
        if rel not in after:
            touched.append(rel)
            _, r = _count_line_diff(before[rel], b"")
            removed_total += r

    violations: list[str] = []
    for rel in touched:
        if any(rel == f or rel.startswith(f.rstrip("/") + "/") for f in forbidden_files):
            violations.append(f"forbidden:{rel}")
            continue
        if not allowed_files:
            continue
        in_allowed = any(rel == f or rel.startswith(f.rstrip("/") + "/") for f in allowed_files)
        if not in_allowed:
            violations.append(f"out_of_scope:{rel}")

    return ScopeResult(
        files_touched=touched,
        diff_added=added_total,
        diff_removed=removed_total,
        violations=violations,
    )
