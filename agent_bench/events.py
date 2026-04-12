"""Event dataclasses captured by the tracer decorators.

Every recorded event is immutable and cheap to serialize. The session owns a
list of events; metrics are derived from that list, never mutated in place.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class LLMCallEvent:
    """A single invocation of the agent's LLM seam.

    ``input_tokens`` and ``output_tokens`` are estimates. The tokenizer that
    produced them is recorded in ``tokenizer`` so downstream metrics can flag
    approximate counts.
    """

    step: int
    task_id: str
    model: str
    prompt_chars: int
    response_chars: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    tokenizer: str
    wall_time_sec: float
    returncode: int
    error: str = ""
    token_source: str = "estimated"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolCallEvent:
    """A single tool dispatch inside the agent loop."""

    step: int
    task_id: str
    name: str
    args_repr: str
    result_chars: int
    wall_time_sec: float
    ok: bool
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskResult:
    """The full outcome of running one fixture.

    Populated by the FixtureRunner after the agent finishes and verification
    has run. ``success`` means the test command exits 0 AND no scope
    violations were detected. Everything else is diagnostic.
    """

    task_id: str
    fixture_path: str
    success: bool
    exit_reason: str
    wall_time_sec: float
    llm_calls: list[LLMCallEvent]
    tool_calls: list[ToolCallEvent]
    tests_passed_before: bool
    tests_passed_after: bool
    scope_violations: list[str]
    files_touched: list[str]
    diff_added: int
    diff_removed: int
    agent_error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total_input_tokens(self) -> int:
        return sum(e.input_tokens for e in self.llm_calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(e.output_tokens for e in self.llm_calls)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def steps(self) -> int:
        return len(self.llm_calls)

    @property
    def tool_call_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ev in self.tool_calls:
            counts[ev.name] = counts.get(ev.name, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "fixture_path": self.fixture_path,
            "success": self.success,
            "exit_reason": self.exit_reason,
            "wall_time_sec": self.wall_time_sec,
            "steps": self.steps,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "tool_call_counts": self.tool_call_counts,
            "tests_passed_before": self.tests_passed_before,
            "tests_passed_after": self.tests_passed_after,
            "scope_violations": list(self.scope_violations),
            "files_touched": list(self.files_touched),
            "diff_added": self.diff_added,
            "diff_removed": self.diff_removed,
            "agent_error": self.agent_error,
            "llm_calls": [e.to_dict() for e in self.llm_calls],
            "tool_calls": [e.to_dict() for e in self.tool_calls],
            "extra": dict(self.extra),
        }
