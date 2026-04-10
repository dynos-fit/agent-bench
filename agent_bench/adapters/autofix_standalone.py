"""Zero-touch adapter for the ``autofix`` package in this repo.

This adapter does two things:

1. At import / ``install()`` time, it monkey-patches
   ``autofix.llm_backend.run_prompt`` and ``autofix.agent_loop._execute_action``
   to wrap them with the benchmark's ``trace_llm`` / ``trace_tool`` decorators.
   The autofix codebase is not modified on disk. If the session stack is
   empty when those functions are called, the decorators are no-ops, so
   this patch is safe to leave installed even outside a benchmark run.

2. ``build_agent()`` returns an ``AgentCallable`` that runs the review loop
   followed by one fix loop per returned finding, using the real
   ``run_review_agent_loop`` and ``run_agent_loop`` entry points. This gives
   the runner a realistic end-to-end measurement of review + fix, without
   invoking the Git / PR / worktree machinery that ``backend.py`` layers on.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable

from agent_bench.decorators import trace_llm, trace_tool
from agent_bench.fixture import Fixture

_INSTALLED = False


def _tool_name_from_action(args: tuple, kwargs: dict, _result: Any) -> str:
    action = kwargs.get("action") if "action" in kwargs else (args[0] if args else None)
    if isinstance(action, dict):
        return str(action.get("action") or "unknown")
    return "unknown"


def install() -> None:
    """Patch autofix.llm_backend.run_prompt and autofix.agent_loop._execute_action."""
    global _INSTALLED
    if _INSTALLED:
        return

    try:
        from autofix import agent_loop, llm_backend
    except ImportError as exc:  # pragma: no cover - adapter-specific
        raise RuntimeError(
            "autofix package not importable — is the repo installed or on PYTHONPATH?"
        ) from exc

    # Wrap run_prompt so every model call is measured.
    original_run_prompt = llm_backend.run_prompt

    @trace_llm(
        prompt_from=lambda a, k, r: (k.get("prompt") if "prompt" in k else (a[0] if a else "")) or "",
        response_from=lambda a, k, r: getattr(r, "stdout", "") if r is not None else "",
        returncode_from=lambda a, k, r: int(getattr(r, "returncode", 1)) if r is not None else 1,
    )
    def wrapped_run_prompt(*args, **kwargs):
        return original_run_prompt(*args, **kwargs)

    llm_backend.run_prompt = wrapped_run_prompt
    # agent_loop imports run_prompt at module load — rebind there too.
    agent_loop.run_prompt = wrapped_run_prompt

    # Wrap _execute_action so every tool dispatch is counted.
    original_execute = agent_loop._execute_action

    @trace_tool(
        name_from=_tool_name_from_action,
        args_repr_from=lambda a, k, r: "",
        result_from=lambda a, k, r: r if isinstance(r, str) else "",
    )
    def wrapped_execute(*args, **kwargs):
        return original_execute(*args, **kwargs)

    agent_loop._execute_action = wrapped_execute

    _INSTALLED = True


def build_agent(
    *,
    model: str | None = None,
    max_steps: int = 12,
    timeout: int = 300,
) -> Callable[[Path, Fixture], None]:
    """Return an AgentCallable that runs review+fix using the real autofix loops."""
    install()

    from autofix.agent_loop import run_agent_loop, run_review_agent_loop
    from autofix.llm_backend import LLMBackendConfig

    backend_config = LLMBackendConfig(backend="claude_cli")

    def agent(workdir: Path, fixture: Fixture) -> None:
        # Review phase.
        review_prompt = (
            "Audit the Python project at this worktree for bugs.\n"
            f"Focus area hint: {fixture.description}\n"
            "Only report provable bugs in source files. "
            "Return via finish_review when done."
        )
        review_result = run_review_agent_loop(
            root=workdir,
            task_prompt=review_prompt,
            model=model,
            backend_config=backend_config,
            max_steps=max(4, max_steps // 2),
            subprocess_module=subprocess,
            timeout=timeout,
        )

        findings: list[dict] = []
        if review_result.findings_json:
            try:
                parsed = json.loads(review_result.findings_json)
                if isinstance(parsed, list):
                    findings = [f for f in parsed if isinstance(f, dict)]
            except json.JSONDecodeError:
                findings = []

        # Filter to findings inside the scope's allowed_files, falling back to
        # "anything under src/" if the model didn't return structured paths.
        scoped: list[dict] = []
        for f in findings:
            file_path = str(f.get("file") or "")
            if not file_path:
                continue
            if fixture.allowed_files and not any(
                file_path == a or file_path.startswith(a.rstrip("/") + "/")
                for a in fixture.allowed_files
            ):
                continue
            scoped.append(f)

        # If the review returned nothing plausibly actionable, still attempt
        # a single fix pass seeded by the fixture description — this is what
        # users measure when they're benchmarking the *fix* loop alone.
        if not scoped:
            scoped = [{"description": fixture.description, "file": (fixture.allowed_files or [""])[0]}]

        # Fix phase — one attempt per finding, bounded by max_steps each.
        for finding in scoped[:3]:
            task_prompt = (
                "Fix the following issue in the current worktree:\n"
                f"File: {finding.get('file', '')}\n"
                f"Issue: {finding.get('description', fixture.description)}\n"
                f"Scope: only modify files within {fixture.allowed_files}.\n"
                "Keep the change minimal. Return finish when done."
            )
            run_agent_loop(
                root=workdir,
                task_prompt=task_prompt,
                model=model,
                backend_config=backend_config,
                max_steps=max_steps,
                subprocess_module=subprocess,
                timeout=timeout,
            )

    return agent
