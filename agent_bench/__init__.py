"""agent_bench — a portable, decorator-first benchmark harness for coding agents.

The harness is designed so that instrumenting an existing agent codebase requires
at most two decorators: ``@trace_llm`` on the single LLM-call seam and
``@trace_tool`` on the tool dispatcher. A third decorator, ``@benchmark_task``,
is optional and scopes an entire task invocation.

When no ``BenchmarkSession`` is active the decorators are pure pass-throughs and
add only an ``is_active`` thread-local check of overhead. When a session is
active, every LLM call and tool call is recorded into that session, and the
``FixtureRunner`` reads the resulting events to compute metrics.

The public API is intentionally tiny:

    from agent_bench import (
        trace_llm,
        trace_tool,
        benchmark_task,
        BenchmarkSession,
        FixtureRunner,
        record_llm_call,
        record_tool_call,
        traced,
        apply_patch_specs,
        load_patch_specs,
        read_trace_events,
    )
"""

from agent_bench.decorators import (
    benchmark_task,
    record_llm_call,
    record_tool_call,
    trace_llm,
    trace_tool,
)
from agent_bench.events import LLMCallEvent, TaskResult, ToolCallEvent
from agent_bench.instrumentation import apply_patch_specs, load_patch_specs, read_trace_events, traced
from agent_bench.runner import AgentCallable, FixtureRunner
from agent_bench.session import BenchmarkSession, current_session

__all__ = [
    "AgentCallable",
    "BenchmarkSession",
    "FixtureRunner",
    "LLMCallEvent",
    "TaskResult",
    "ToolCallEvent",
    "benchmark_task",
    "current_session",
    "record_llm_call",
    "record_tool_call",
    "traced",
    "apply_patch_specs",
    "load_patch_specs",
    "read_trace_events",
    "trace_llm",
    "trace_tool",
]

__version__ = "0.1.0"
