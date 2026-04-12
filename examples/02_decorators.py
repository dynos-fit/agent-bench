#!/usr/bin/env python3
"""Using @trace_llm and @trace_tool decorators to instrument a fake agent.

Run:
    python examples/02_decorators.py
"""

from agent_bench import BenchmarkSession, trace_llm, trace_tool


# Decorate your LLM seam — when no session is active, this is a passthrough.
@trace_llm
def call_llm(prompt: str, *, model: str = "fake") -> str:
    """Fake LLM that just echoes back."""
    return f"Sure, I'll fix that: {prompt[:30]}..."


# Decorate your tool dispatcher.
@trace_tool
def run_tool(name: str, *, args: str = "") -> str:
    """Fake tool that always succeeds."""
    return f"[{name}] done"


# --- Run a fake agent loop inside a session ---

with BenchmarkSession(task_id="demo-decorators", model="fake") as session:
    # Step 1: agent thinks
    response = call_llm("Read the file and find the bug")

    # Step 2: agent reads a file
    run_tool("read_file", args="src/main.py")

    # Step 3: agent thinks again
    call_llm("I see the bug, fixing it now")

    # Step 4: agent writes the fix
    run_tool("write_file", args="src/main.py")

    # Step 5: agent verifies
    run_tool("run_tests", args="pytest tests/ -q")

print(f"\nResults:")
print(f"  LLM calls:   {session.steps}")
print(f"  Tool calls:  {session.tool_call_counts}")
print(f"  Tokens:      {session.total_tokens}")
