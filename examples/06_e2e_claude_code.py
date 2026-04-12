#!/usr/bin/env python3
"""End-to-end benchmark: Claude Code CLI solving real fixtures.

This example uses `claude -p` (non-interactive/print mode) as the agent.
Claude Code reads the bug description, inspects the fixture files, writes
a fix, and agent-bench measures tokens, tool calls, wall time, and
correctness.

Prerequisites:
    - Claude Code CLI installed (`claude --version` works)
    - Authenticated (`claude` can make API calls)

Run from the repo root:
    PYTHONPATH=. python examples/06_e2e_claude_code.py

By default runs against just the `off_by_one` fixture (~$0.01-0.05).
Change FIXTURES_TO_RUN to run more.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from agent_bench import BenchmarkSession, record_llm_call, record_tool_call
from agent_bench.runner import FixtureRunner, RunnerConfig
from agent_bench.metrics import summarize
from agent_bench.reporter import write_report

# ---------------------------------------------------------------------------
# Config — adjust these
# ---------------------------------------------------------------------------

FIXTURES_TO_RUN = ["off_by_one"]  # try ["off_by_one", "missing_return"] for more
MODEL = "sonnet"                   # claude code model hint
MAX_TURNS = 10                     # claude needs ~5-8 turns for read→plan→edit→verify
MAX_BUDGET = 0.25                  # dollar cap per fixture
REPORT_DIR = Path("reports/claude-code-e2e")

# ---------------------------------------------------------------------------
# The agent: wraps `claude -p` as a subprocess
# ---------------------------------------------------------------------------


def claude_code_agent(workdir: Path, fixture) -> None:
    """Invoke Claude Code CLI to fix a bug in workdir.

    Claude receives:
    - The fixture description (what's wrong)
    - The allowed files (scope)
    - Instructions to fix the bug and make tests pass

    We parse the JSON output to extract exact token usage and record it
    into the active BenchmarkSession.
    """

    prompt = (
        f"You are in {workdir}. There is a bug: {fixture.description}\n\n"
        f"Allowed files to edit: {fixture.allowed_files}\n"
        f"Forbidden files: {fixture.forbidden_files}\n\n"
        f"Fix the bug so the tests pass. The test command is:\n"
        f"  {' '.join(fixture.test_command)}\n\n"
        f"Read the relevant source file, find the bug, fix it. "
        f"Do NOT modify test files."
    )

    # Record the prompt as an LLM call (the "planning" step).
    record_tool_call(name="claude_code_invoke", args_repr=f"turns={MAX_TURNS}")

    cmd = [
        "claude",
        "-p", prompt,
        "--output-format", "json",
        "--no-session-persistence",
        "--max-turns", str(MAX_TURNS),
        "--max-budget-usd", str(MAX_BUDGET),
        # acceptEdits: Claude can read + write files but not run arbitrary
        # bash. Without this, Claude can't edit files in the temp workdir
        # because it's not a trusted workspace.
        "--permission-mode", "acceptEdits",
    ]

    start = time.monotonic()
    try:
        result = subprocess.run(
            cmd,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        record_llm_call(
            prompt=prompt[:200],
            response="[TIMEOUT after 120s]",
            model=MODEL,
            prompt_tokens=0,
            completion_tokens=0,
            token_source="exact",
        )
        return

    elapsed = time.monotonic() - start

    # Parse Claude's JSON response.
    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError):
        # Claude didn't return valid JSON — record what we can.
        record_llm_call(
            prompt=prompt[:200],
            response=result.stdout[:500] if result.stdout else "[no output]",
            model=MODEL,
            wall_time_sec=elapsed,
        )
        return

    # Extract token usage from the JSON response.
    # Claude Code reports tokens across several fields:
    #   input_tokens        — non-cached prompt tokens
    #   cache_creation_input_tokens — tokens written to cache (billed)
    #   cache_read_input_tokens     — tokens read from cache (cheaper)
    #   output_tokens       — completion tokens
    usage = data.get("usage", {})
    input_tokens = usage.get("input_tokens", 0)
    cache_create = usage.get("cache_creation_input_tokens", 0)
    cache_read = usage.get("cache_read_input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    total_input = input_tokens + cache_create + cache_read

    response_text = data.get("result", "")
    num_turns = data.get("num_turns", 1)
    cost = data.get("total_cost_usd", 0)

    # Record the main LLM interaction with exact tokens.
    record_llm_call(
        prompt=prompt[:500],
        response=response_text[:500] if response_text else "",
        model=MODEL,
        wall_time_sec=elapsed,
        prompt_tokens=total_input,
        completion_tokens=output_tokens,
        token_source="exact",
    )

    # Record individual turns as tool calls for granularity.
    for i, iteration in enumerate(usage.get("iterations", [])):
        record_tool_call(
            name=f"claude_turn_{i+1}",
            args_repr=f"in={iteration.get('input_tokens', 0)} out={iteration.get('output_tokens', 0)}",
        )

    print(f"    Claude: {num_turns} turns, {total_input}+{output_tokens} tokens, ${cost:.4f}, {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# Run it
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("agent-bench + Claude Code CLI — end-to-end example")
    print("=" * 60)
    print(f"Fixtures: {FIXTURES_TO_RUN}")
    print(f"Model:    {MODEL}")
    print(f"Budget:   ${MAX_BUDGET}/fixture, {MAX_TURNS} max turns")
    print()

    # Check claude is available.
    try:
        version = subprocess.run(
            ["claude", "--version"],
            capture_output=True, text=True, timeout=5,
        )
        print(f"Claude Code: {version.stdout.strip()}")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("ERROR: `claude` CLI not found. Install Claude Code first.")
        sys.exit(1)

    print()

    runner = FixtureRunner(
        agent=claude_code_agent,
        fixtures_dir="fixtures/python_small",
        config=RunnerConfig(
            test_timeout_sec=30,
            model_hint=MODEL,
        ),
    )

    results = runner.run_all(only=FIXTURES_TO_RUN)
    summary = summarize(results)

    # Print per-fixture results.
    print()
    print("-" * 60)
    for r in results:
        status = "PASS" if r.success else "FAIL"
        print(
            f"  [{status}] {r.task_id:<30} "
            f"{r.exit_reason:<15} "
            f"tokens={sum(e.input_tokens + e.output_tokens for e in r.llm_calls):>6} "
            f"wall={r.wall_time_sec:.1f}s"
        )

    print("-" * 60)
    print(f"  Pass rate:     {summary.pass_rate:.0%} ({summary.resolved}/{summary.total_tasks})")
    print(f"  Total tokens:  {summary.total_tokens:,}")
    print(f"  Total cost:    ${summary.total_cost_usd:.4f}")
    print()

    # Write report.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    run_json, summary_md = write_report(
        REPORT_DIR, results, summary,
        config={
            "agent": "claude-code-cli",
            "model": MODEL,
            "max_turns": MAX_TURNS,
            "max_budget": MAX_BUDGET,
            "fixtures": FIXTURES_TO_RUN,
        },
    )
    print(f"  Report: {run_json}")
    print(f"  Summary: {summary_md}")


if __name__ == "__main__":
    main()
