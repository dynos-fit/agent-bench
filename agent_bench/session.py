"""BenchmarkSession — the thread-local scope that makes the tracer decorators live.

Outside a session the decorators do nothing. Inside a session they record
``LLMCallEvent`` and ``ToolCallEvent`` instances into the currently-active
session object. Sessions are reentrant per-thread via a stack, which lets
you nest a fixture run inside a larger benchmark run without losing state.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_bench.events import LLMCallEvent, ToolCallEvent


_state = threading.local()


def _stack() -> list["BenchmarkSession"]:
    stack = getattr(_state, "stack", None)
    if stack is None:
        stack = []
        _state.stack = stack
    return stack


def current_session() -> "BenchmarkSession | None":
    """Return the innermost active session on this thread, or None."""
    stack = _stack()
    return stack[-1] if stack else None


class BenchmarkSession:
    """Scope that collects tracer events.

    Use as a context manager. Metrics should be read after ``__exit__`` has
    returned — inside the ``with`` block the event lists may still be growing.

        with BenchmarkSession(task_id="off_by_one") as session:
            my_agent.solve(workdir)
        print(session.total_tokens, session.steps)
    """

    def __init__(self, *, task_id: str, model: str = "") -> None:
        self.task_id = task_id
        self.model = model
        self.llm_calls: list[LLMCallEvent] = []
        self.tool_calls: list[ToolCallEvent] = []
        self._step = 0
        self._started_at: float | None = None
        self._ended_at: float | None = None

    # --- lifecycle ----------------------------------------------------------

    def __enter__(self) -> "BenchmarkSession":
        self._started_at = time.monotonic()
        _stack().append(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._ended_at = time.monotonic()
        stack = _stack()
        if stack and stack[-1] is self:
            stack.pop()

    # --- recording (called by decorators) -----------------------------------

    def next_step(self) -> int:
        self._step += 1
        return self._step

    def record_llm(self, event: "LLMCallEvent") -> None:
        self.llm_calls.append(event)

    def record_tool(self, event: "ToolCallEvent") -> None:
        self.tool_calls.append(event)

    # --- derived values -----------------------------------------------------

    @property
    def wall_time_sec(self) -> float:
        if self._started_at is None:
            return 0.0
        end = self._ended_at if self._ended_at is not None else time.monotonic()
        return end - self._started_at

    @property
    def steps(self) -> int:
        return len(self.llm_calls)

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
    def tool_call_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ev in self.tool_calls:
            counts[ev.name] = counts.get(ev.name, 0) + 1
        return counts
