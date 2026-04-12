"""Fixture loading.

A fixture is a self-contained bug with a known, test-enforced fix. Each
fixture directory looks like::

    fixture_name/
    ├── fixture.json      # metadata + scope + test_command
    └── bugged/           # starting state, tests FAIL here
        ├── src/...
        └── tests/...

``fixture.json`` schema::

    {
      "id": "off_by_one",
      "name": "human-readable title",
      "category": "logic-error",
      "severity": "high",
      "difficulty": "easy",
      "description": "one-line description used in the task prompt",
      "scope": {
        "allowed_files": ["src/aggregate.py"],
        "forbidden_files": ["tests/"]
      },
      "test_command": ["python3", "-m", "pytest", "tests/", "-q"]
    }

Only ``id``, ``description``, ``scope``, and ``test_command`` are required.
Everything else is metadata for reporting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Fixture:
    root: Path
    data: dict[str, Any]
    _bugged_dir_override: Path | None = field(default=None, repr=False)

    @property
    def id(self) -> str:
        return str(self.data.get("id") or self.root.name)

    @property
    def name(self) -> str:
        return str(self.data.get("name") or self.id)

    @property
    def description(self) -> str:
        return str(self.data.get("description") or "")

    @property
    def category(self) -> str:
        return str(self.data.get("category") or "unknown")

    @property
    def severity(self) -> str:
        return str(self.data.get("severity") or "medium")

    @property
    def difficulty(self) -> str:
        return str(self.data.get("difficulty") or "medium")

    @property
    def bugged_dir(self) -> Path:
        if self._bugged_dir_override is not None:
            return self._bugged_dir_override
        return self.root / "bugged"

    @property
    def allowed_files(self) -> list[str]:
        scope = self.data.get("scope") or {}
        values = scope.get("allowed_files") or []
        return [str(v) for v in values if isinstance(v, str)]

    @property
    def forbidden_files(self) -> list[str]:
        scope = self.data.get("scope") or {}
        values = scope.get("forbidden_files") or []
        return [str(v) for v in values if isinstance(v, str)]

    @property
    def test_command(self) -> list[str]:
        cmd = self.data.get("test_command") or ["python3", "-m", "pytest", "-q"]
        if not isinstance(cmd, list):
            raise ValueError(f"fixture {self.id}: test_command must be a list")
        return [str(c) for c in cmd]

    @property
    def verification_steps(self) -> list[dict[str, Any]]:
        return list(self.data.get("verification") or [])

    def task_prompt(self, workdir: Path) -> str:
        """Render a task prompt for the agent based on the fixture metadata."""
        allowed = ", ".join(self.allowed_files) or "(the main source files)"
        return (
            "You are working inside a small Python project at "
            f"{workdir}. A test suite exists at tests/ and currently fails.\n\n"
            f"Issue: {self.description}\n\n"
            f"Constraint: only modify files within: {allowed}.\n"
            "Do not modify test files. Keep changes minimal and focused.\n"
            "When done, run the test suite and return finish."
        )


@dataclass(frozen=True)
class FixtureSet:
    fixtures: list[Fixture] = field(default_factory=list)

    def __iter__(self):
        return iter(self.fixtures)

    def __len__(self) -> int:
        return len(self.fixtures)

    def filter(self, ids: list[str] | None) -> "FixtureSet":
        if not ids:
            return self
        wanted = set(ids)
        return FixtureSet([f for f in self.fixtures if f.id in wanted])


def load_fixture(path: Path) -> Fixture:
    path = path.resolve()
    fixture_json = path / "fixture.json"
    if not fixture_json.exists():
        raise FileNotFoundError(f"{path} has no fixture.json")
    data = json.loads(fixture_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{fixture_json} must contain a JSON object")
    if not (path / "bugged").is_dir():
        raise FileNotFoundError(f"{path} has no bugged/ directory")
    return Fixture(root=path, data=data)


def load_fixtures(root: Path) -> FixtureSet:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"fixtures root not found: {root}")
    fixtures: list[Fixture] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if not (child / "fixture.json").exists():
            continue
        fixtures.append(load_fixture(child))
    return FixtureSet(fixtures)
