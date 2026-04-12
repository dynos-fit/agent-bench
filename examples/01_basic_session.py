#!/usr/bin/env python3
"""Simplest possible agent-bench usage: open a session, fake some calls, read metrics.

Run:
    python examples/01_basic_session.py
"""

from agent_bench import BenchmarkSession, record_llm_call, record_tool_call

# Open a session — everything recorded inside goes into this session.
with BenchmarkSession(task_id="demo", model="fake-model") as session:

    # Simulate an LLM call (manual recording).
    record_llm_call(
        prompt="Fix the off-by-one bug in aggregate.py",
        response="I'll read the file first.",
        model="fake-model",
    )

    # Simulate a tool call.
    record_tool_call(name="read_file", args_repr="aggregate.py")

    # Simulate another LLM call.
    record_llm_call(
        prompt="Now I see the bug. Changing range(len(values)-1) to range(len(values)).",
        response="Here is the fix...",
        model="fake-model",
    )

    # Simulate an edit tool call.
    record_tool_call(name="write_file", args_repr="aggregate.py")

# Session is closed — read the metrics.
print(f"Steps (LLM calls): {session.steps}")
print(f"Total tokens:      {session.total_tokens}")
print(f"Input tokens:      {session.total_input_tokens}")
print(f"Output tokens:     {session.total_output_tokens}")
print(f"Tool calls:        {session.tool_call_counts}")
print(f"Wall time:         {session.wall_time_sec:.2f}s")
