#!/usr/bin/env python3
"""Run a single fixture with a dummy agent to see the full pipeline.

This uses the actual FixtureRunner against a real fixture from the repo.
The dummy agent does nothing (so the test will fail), but you can see
exactly what TaskResult looks like.

Run from the repo root:
    python examples/04_run_fixture.py
"""

from pathlib import Path
from agent_bench import trace_llm, trace_tool
from agent_bench.runner import FixtureRunner, RunnerConfig
from agent_bench.metrics import summarize


@trace_llm
def fake_llm(prompt: str) -> str:
    return "I don't know how to fix this."


@trace_tool
def fake_tool(name: str) -> str:
    return "ok"


def dummy_agent(workdir: Path, fixture) -> None:
    """An agent that 'tries' but does nothing useful."""
    fake_llm(f"Please fix: {fixture.description}")
    fake_tool("read_file")
    fake_llm("I give up.")


runner = FixtureRunner(
    agent=dummy_agent,
    fixtures_dir="fixtures/python_small",
    config=RunnerConfig(
        test_timeout_sec=30,
        keep_workdirs=False,
    ),
)

# Run just one fixture.
results = runner.run_all(only=["off_by_one"])
result = results[0]

print(f"Task:           {result.task_id}")
print(f"Success:        {result.success}")
print(f"Exit reason:    {result.exit_reason}")
print(f"LLM calls:      {len(result.llm_calls)}")
print(f"Tool calls:     {len(result.tool_calls)}")
print(f"Tests before:   {'pass' if result.tests_passed_before else 'fail'}")
print(f"Tests after:    {'pass' if result.tests_passed_after else 'fail'}")
print(f"Scope clean:    {len(result.scope_violations) == 0}")
print(f"Wall time:      {result.wall_time_sec:.2f}s")

# Aggregate summary (even for 1 task).
summary = summarize(results)
print(f"\nPass rate:      {summary.pass_rate:.0%}")
print(f"Total tokens:   {summary.total_tokens}")
