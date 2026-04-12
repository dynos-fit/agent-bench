"""TDD-red tests for runner timeout enforcement (task-20260411-002, seg-3).

These tests target acceptance criteria C15, C16, C17 from the spec.
They are written BEFORE production code exists and must be RED on current
main (d1cb0bb / 79a3784).  They turn GREEN after seg-1 + seg-2 land.

Test 1 (subprocess path) fails because RunnerConfig does not yet have
``subprocess_mode`` / ``subprocess_script`` fields.

Test 2 (thread+join path) fails because run_one calls self.agent
synchronously with no timeout enforcement -- the agent blocks for 5s,
then returns with exit_reason != "timed_out".

Test 3 (backward compat) may pass on current main -- timeout 0 with a
fast agent already works and the agent returns immediately.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from agent_bench.runner import FixtureRunner, RunnerConfig
from agent_bench.fixture import Fixture


# ---------------------------------------------------------------------------
# Synthetic fixture helper (inline copy from tests/test_cli_adapter.py)
# ---------------------------------------------------------------------------


def _make_failred_fixture(fixtures_root: Path, fixture_id: str = "fx1") -> Path:
    """Create a minimal fixture whose tests FAIL (fail-red).

    Returns ``fixtures_root`` so the caller can pass it straight to
    ``FixtureRunner(fixtures_dir=...)``.
    """
    fixture_dir = fixtures_root / fixture_id
    bugged = fixture_dir / "bugged"
    bugged.mkdir(parents=True, exist_ok=True)
    (bugged / "answer.py").write_text("VALUE = 0\n", encoding="utf-8")
    (bugged / "test_answer.py").write_text(
        "from answer import VALUE\n\n"
        "def test_value():\n"
        "    assert VALUE == 1\n",
        encoding="utf-8",
    )
    fixture_json = {
        "id": fixture_id,
        "name": fixture_id,
        "category": "logic-error",
        "severity": "low",
        "difficulty": "easy",
        "description": "VALUE should be 1",
        "scope": {
            "allowed_files": ["answer.py"],
            "forbidden_files": ["test_answer.py"],
        },
        "test_command": [sys.executable, "-m", "pytest", "test_answer.py", "-q"],
    }
    (fixture_dir / "fixture.json").write_text(
        json.dumps(fixture_json), encoding="utf-8"
    )
    return fixtures_root


# ---------------------------------------------------------------------------
# Test 1 -- C15 subprocess path
# ---------------------------------------------------------------------------


@pytest.mark.timeout(10)
def test_subprocess_timeout_kills_runaway_agent(tmp_path: Path) -> None:
    """Subprocess dispatch: a sleepy script must be killed after 1s.

    TDD-red on current main: RunnerConfig(subprocess_mode=True, ...)
    raises TypeError because the field does not exist yet.
    """
    # Write a runaway script that sleeps longer than the budget.
    # NB: sleep duration intentionally short (5s) for TDD-red speed;
    # after production lands, timeout fires at 1s, well before the sleep
    # expires.
    sleepy_py = tmp_path / "sleepy.py"
    sleepy_py.write_text(
        "import time\n"
        "if __name__ == '__main__':\n"
        "    time.sleep(5)\n",
        encoding="utf-8",
    )

    # Minimal patch config (empty list -- valid JSON, no patches).
    patch_config = tmp_path / "patch_config.json"
    patch_config.write_text("[]", encoding="utf-8")

    # Build a synthetic fail-red fixture.
    fixtures_root = tmp_path / "fixtures"
    _make_failred_fixture(fixtures_root, "fx1")

    # Construct runner with subprocess dispatch fields (do not exist on
    # current main -- this line will raise TypeError).
    config = RunnerConfig(
        subprocess_mode=True,
        subprocess_script=str(sleepy_py),
        agent_timeout_sec=1,
        patch_config_path=patch_config,
        skip_pre_check=True,
    )

    runner = FixtureRunner(
        agent=None,
        fixtures_dir=fixtures_root,
        config=config,
    )

    fixture = list(runner.fixtures)[0]
    result = runner.run_one(fixture)

    assert result.exit_reason == "timed_out"
    assert result.success is False
    assert result.wall_time_sec < 5
    assert "exceeded 1s" in result.agent_error


# ---------------------------------------------------------------------------
# Test 2 -- C15 thread+join path
# ---------------------------------------------------------------------------


def _sleepy_agent(workdir: Path, fixture: Fixture) -> None:
    """Agent callable that sleeps longer than any reasonable budget.

    NB: sleep duration intentionally short (5s) for TDD-red speed;
    after production lands, timeout fires at 1s, well before the sleep
    expires.
    """
    time.sleep(5)


@pytest.mark.timeout(10)
def test_thread_timeout_abandons_runaway_agent(tmp_path: Path) -> None:
    """Thread+join dispatch: a sleepy agent must be abandoned after 1s.

    TDD-red on current main: run_one calls self.agent synchronously
    (runner.py:120), blocks for 5s, and returns with exit_reason equal
    to "tests_failed" (not "timed_out") -- assertion fails.

    The runaway daemon thread is intentionally leaked; daemon=True
    ensures pytest can exit even while it is still sleeping.
    """
    fixtures_root = tmp_path / "fixtures"
    _make_failred_fixture(fixtures_root, "fx1")

    # These fields all exist on current main -- no TypeError here.
    config = RunnerConfig(
        agent_timeout_sec=1,
        skip_pre_check=True,
    )

    runner = FixtureRunner(
        agent=_sleepy_agent,
        fixtures_dir=fixtures_root,
        config=config,
    )

    fixture = list(runner.fixtures)[0]
    result = runner.run_one(fixture)

    assert result.exit_reason == "timed_out"
    assert result.success is False
    assert result.wall_time_sec < 3
    assert "thread abandoned" in result.agent_error


# ---------------------------------------------------------------------------
# Test 3 -- backward compat: timeout 0 means unlimited
# ---------------------------------------------------------------------------


def test_timeout_zero_means_unlimited(tmp_path: Path) -> None:
    """agent_timeout_sec=0 with a fast agent must not produce timed_out.

    This test should PASS on both current main and after production
    lands -- it is a backward-compatibility sanity check.
    """

    def _fast_agent(workdir: Path, fixture: Fixture) -> None:
        pass  # finishes instantly

    fixtures_root = tmp_path / "fixtures"
    _make_failred_fixture(fixtures_root, "fx1")

    config = RunnerConfig(
        agent_timeout_sec=0,
        skip_pre_check=True,
    )

    runner = FixtureRunner(
        agent=_fast_agent,
        fixtures_dir=fixtures_root,
        config=config,
    )

    fixture = list(runner.fixtures)[0]
    result = runner.run_one(fixture)

    assert result.exit_reason != "timed_out"
    assert result.wall_time_sec < 2
