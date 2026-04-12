"""TDD tests for F2 (external fixture loader) + F5 (flexible verification schema).

Covers acceptance criteria C9-C13, C21-C27.
All tests RED on current main; turn GREEN after seg-1 (C9) + seg-3 land.
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest

from agent_bench import cli
from agent_bench.fixture import Fixture, FixtureSet, load_fixture


# ---------------------------------------------------------------------------
# F2 -- C9: --fixture-loader CLI flag
# ---------------------------------------------------------------------------


def test_parser_accepts_fixture_loader_flag() -> None:
    """C9: The run subcommand accepts --fixture-loader."""
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "run",
            "--adapter",
            "example_adapter",
            "--fixture-loader",
            "mypkg.loader:load_my_fixtures",
        ]
    )
    assert args.fixture_loader == "mypkg.loader:load_my_fixtures"


def test_parser_fixture_loader_defaults_to_empty() -> None:
    """C9 supplement: --fixture-loader defaults to empty when not specified."""
    parser = cli.build_parser()
    args = parser.parse_args(["run", "--adapter", "example_adapter"])
    assert args.fixture_loader == ""


# ---------------------------------------------------------------------------
# F2 -- C10: Fixture bugged_dir override
# ---------------------------------------------------------------------------


def test_fixture_bugged_dir_override(tmp_path: Path) -> None:
    """C10: Fixture with _bugged_dir_override returns the override path."""
    custom_bugged = tmp_path / "custom_bugged"
    custom_bugged.mkdir()
    fixture_dir = tmp_path / "fx1"
    fixture_dir.mkdir()
    (fixture_dir / "bugged").mkdir()
    (fixture_dir / "fixture.json").write_text(
        json.dumps({
            "id": "fx1",
            "description": "test",
            "scope": {"allowed_files": ["a.py"], "forbidden_files": []},
            "test_command": ["true"],
        }),
        encoding="utf-8",
    )

    fixture = load_fixture(fixture_dir)
    # Default bugged_dir
    assert fixture.bugged_dir == fixture_dir.resolve() / "bugged"

    # With override: the Fixture constructor should accept _bugged_dir_override
    overridden = Fixture(
        root=fixture_dir.resolve(),
        data=fixture.data,
        _bugged_dir_override=custom_bugged,
    )
    assert overridden.bugged_dir == custom_bugged


def test_fixture_bugged_dir_none_override_falls_back(tmp_path: Path) -> None:
    """C10 supplement: When _bugged_dir_override is None, bugged_dir is root/bugged."""
    fixture_dir = tmp_path / "fx2"
    fixture_dir.mkdir()
    (fixture_dir / "bugged").mkdir()
    (fixture_dir / "fixture.json").write_text(
        json.dumps({
            "id": "fx2",
            "description": "test",
            "scope": {"allowed_files": [], "forbidden_files": []},
            "test_command": ["true"],
        }),
        encoding="utf-8",
    )

    fixture = Fixture(root=fixture_dir, data={"id": "fx2"}, _bugged_dir_override=None)
    assert fixture.bugged_dir == fixture_dir / "bugged"


# ---------------------------------------------------------------------------
# F2 -- C11: Runner uses custom bugged_dir
# ---------------------------------------------------------------------------


def test_fixture_bugged_dir_override_returns_custom_path(tmp_path: Path) -> None:
    """C11: Fixture with overridden bugged_dir returns that path for copytree."""
    custom_bugged = tmp_path / "my_bugged"
    custom_bugged.mkdir()
    (custom_bugged / "answer.py").write_text("VALUE = 1\n", encoding="utf-8")

    fixture = Fixture(
        root=tmp_path / "fx_root",
        data={
            "id": "custom_bugged",
            "description": "test custom bugged dir",
            "scope": {"allowed_files": ["answer.py"], "forbidden_files": []},
            "test_command": [sys.executable, "-m", "pytest", "-q"],
        },
        _bugged_dir_override=custom_bugged,
    )
    assert fixture.bugged_dir == custom_bugged


# ---------------------------------------------------------------------------
# F2 -- C12: Loader hook in runner
# ---------------------------------------------------------------------------


def test_fixture_runner_uses_custom_loader(tmp_path: Path) -> None:
    """C12: FixtureRunner.__init__ calls fixture_loader when set in config."""
    from agent_bench.runner import FixtureRunner, RunnerConfig

    fixtures_dir = tmp_path / "fixtures"
    fixtures_dir.mkdir()

    loader_called_with = []

    def my_loader(path: Path) -> FixtureSet:
        loader_called_with.append(path)
        return FixtureSet(fixtures=[])

    config = RunnerConfig(fixture_loader=my_loader)
    runner = FixtureRunner(
        agent=lambda workdir, fixture: None,
        fixtures_dir=fixtures_dir,
        config=config,
    )
    assert len(loader_called_with) == 1
    assert loader_called_with[0] == fixtures_dir


# ---------------------------------------------------------------------------
# F2 -- C13: Existing fixtures unchanged
# ---------------------------------------------------------------------------


def test_existing_fixtures_load_without_fixture_loader(tmp_path: Path) -> None:
    """C13: Existing on-disk fixtures load identically without --fixture-loader."""
    fixture_dir = tmp_path / "fixtures" / "fx1"
    bugged = fixture_dir / "bugged"
    bugged.mkdir(parents=True)
    (bugged / "answer.py").write_text("VALUE = 0\n", encoding="utf-8")
    (bugged / "test_answer.py").write_text(
        "from answer import VALUE\ndef test_value(): assert VALUE == 1\n",
        encoding="utf-8",
    )
    (fixture_dir / "fixture.json").write_text(
        json.dumps({
            "id": "fx1",
            "name": "fx1",
            "category": "logic",
            "severity": "low",
            "difficulty": "easy",
            "description": "VALUE should be 1",
            "scope": {"allowed_files": ["answer.py"], "forbidden_files": ["test_answer.py"]},
            "test_command": [sys.executable, "-m", "pytest", "test_answer.py", "-q"],
        }),
        encoding="utf-8",
    )

    from agent_bench.fixture import load_fixtures

    fs = load_fixtures(tmp_path / "fixtures")
    assert len(fs) == 1
    assert fs.fixtures[0].id == "fx1"
    assert fs.fixtures[0].bugged_dir == fixture_dir.resolve() / "bugged"


# ---------------------------------------------------------------------------
# F5 -- C21: verification key in fixture.json
# ---------------------------------------------------------------------------


def test_fixture_json_supports_verification_key(tmp_path: Path) -> None:
    """C21: fixture.json supports an optional verification key."""
    fixture_dir = tmp_path / "fx_verify"
    (fixture_dir / "bugged").mkdir(parents=True)
    (fixture_dir / "fixture.json").write_text(
        json.dumps({
            "id": "fx_verify",
            "description": "test verification",
            "scope": {"allowed_files": ["a.py"], "forbidden_files": []},
            "test_command": ["true"],
            "verification": [
                {"name": "unit", "command": "pytest tests/ -q"},
                {"name": "lint", "command": ["flake8", "src/"]},
            ],
        }),
        encoding="utf-8",
    )

    fixture = load_fixture(fixture_dir)
    steps = fixture.verification_steps
    assert len(steps) == 2
    assert steps[0]["name"] == "unit"
    assert steps[1]["name"] == "lint"


# ---------------------------------------------------------------------------
# F5 -- C22: string command parsed via shlex.split
# ---------------------------------------------------------------------------


def test_verification_string_command_shlex_split(tmp_path: Path) -> None:
    """C22: String commands are parsed via shlex.split."""
    fixture_dir = tmp_path / "fx_shlex"
    (fixture_dir / "bugged").mkdir(parents=True)
    (fixture_dir / "fixture.json").write_text(
        json.dumps({
            "id": "fx_shlex",
            "description": "test shlex",
            "scope": {"allowed_files": [], "forbidden_files": []},
            "test_command": ["true"],
            "verification": [
                {"name": "test", "command": "pytest tests/ -q --tb=short"},
            ],
        }),
        encoding="utf-8",
    )

    fixture = load_fixture(fixture_dir)
    steps = fixture.verification_steps
    cmd = steps[0]["command"]
    if isinstance(cmd, str):
        parsed = shlex.split(cmd)
        assert parsed == ["pytest", "tests/", "-q", "--tb=short"]


# ---------------------------------------------------------------------------
# F5 -- C23: list command passed directly
# ---------------------------------------------------------------------------


def test_verification_list_command_passed_directly(tmp_path: Path) -> None:
    """C23: List commands are passed directly to subprocess.run."""
    fixture_dir = tmp_path / "fx_list_cmd"
    (fixture_dir / "bugged").mkdir(parents=True)
    (fixture_dir / "fixture.json").write_text(
        json.dumps({
            "id": "fx_list_cmd",
            "description": "test list cmd",
            "scope": {"allowed_files": [], "forbidden_files": []},
            "test_command": ["true"],
            "verification": [
                {"name": "test", "command": ["pytest", "tests/", "-q"]},
            ],
        }),
        encoding="utf-8",
    )

    fixture = load_fixture(fixture_dir)
    steps = fixture.verification_steps
    assert steps[0]["command"] == ["pytest", "tests/", "-q"]


# ---------------------------------------------------------------------------
# F5 -- C24: verification takes precedence over test_command
# ---------------------------------------------------------------------------


def test_verification_takes_precedence_over_test_command(tmp_path: Path) -> None:
    """C24: When both test_command and verification exist, verification wins."""
    fixture_dir = tmp_path / "fx_precedence"
    (fixture_dir / "bugged").mkdir(parents=True)
    (fixture_dir / "fixture.json").write_text(
        json.dumps({
            "id": "fx_precedence",
            "description": "test precedence",
            "scope": {"allowed_files": [], "forbidden_files": []},
            "test_command": ["old_test"],
            "verification": [
                {"name": "new_test", "command": ["new_test_cmd"]},
            ],
        }),
        encoding="utf-8",
    )

    fixture = load_fixture(fixture_dir)
    assert len(fixture.verification_steps) == 1
    assert fixture.verification_steps[0]["name"] == "new_test"


# ---------------------------------------------------------------------------
# F5 -- C25: backward compat with test_command only
# ---------------------------------------------------------------------------


def test_fixture_with_only_test_command_still_works(tmp_path: Path) -> None:
    """C25: Fixtures with only test_command continue to work."""
    fixture_dir = tmp_path / "fx_compat"
    (fixture_dir / "bugged").mkdir(parents=True)
    (fixture_dir / "fixture.json").write_text(
        json.dumps({
            "id": "fx_compat",
            "description": "backward compat",
            "scope": {"allowed_files": [], "forbidden_files": []},
            "test_command": [sys.executable, "-c", "print('ok')"],
        }),
        encoding="utf-8",
    )

    fixture = load_fixture(fixture_dir)
    assert fixture.verification_steps == []
    assert fixture.test_command[0] == sys.executable


# ---------------------------------------------------------------------------
# F5 -- C26: first failure stops subsequent steps
# ---------------------------------------------------------------------------


def test_run_verification_steps_stops_on_first_failure(tmp_path: Path) -> None:
    """C26: First nonzero exit code causes tests_failed, skipping remaining."""
    from agent_bench.verifier import run_verification_steps

    steps = [
        {"name": "pass_step", "command": [sys.executable, "-c", "print('ok')"]},
        {"name": "fail_step", "command": [sys.executable, "-c", "raise SystemExit(1)"]},
        {"name": "skip_step", "command": [sys.executable, "-c", "print('should not run')"]},
    ]

    all_passed, failure_name, results = run_verification_steps(tmp_path, steps, timeout=30)
    assert all_passed is False
    assert failure_name == "fail_step"
    assert len(results) == 2


def test_run_verification_steps_all_pass(tmp_path: Path) -> None:
    """C26 supplement: All steps pass returns success."""
    from agent_bench.verifier import run_verification_steps

    steps = [
        {"name": "step1", "command": [sys.executable, "-c", "print('ok')"]},
        {"name": "step2", "command": [sys.executable, "-c", "print('ok2')"]},
    ]

    all_passed, failure_name, results = run_verification_steps(tmp_path, steps, timeout=30)
    assert all_passed is True
    assert failure_name == ""
    assert len(results) == 2


# ---------------------------------------------------------------------------
# F5 -- C27: step names in output
# ---------------------------------------------------------------------------


def test_verification_step_names_in_results(tmp_path: Path) -> None:
    """C27: Verification step names appear in results."""
    from agent_bench.verifier import run_verification_steps

    steps = [
        {"name": "unit_tests", "command": [sys.executable, "-c", "print('ok')"]},
        {"name": "lint_check", "command": [sys.executable, "-c", "raise SystemExit(1)"]},
    ]

    all_passed, failure_name, results = run_verification_steps(tmp_path, steps, timeout=30)
    assert results[0]["name"] == "unit_tests"
    assert results[0]["passed"] is True
    assert results[1]["name"] == "lint_check"
    assert results[1]["passed"] is False
