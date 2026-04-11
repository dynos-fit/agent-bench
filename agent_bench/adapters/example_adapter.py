"""Minimal example adapter — template for wiring a target codebase to agent_bench.

This module exists as a runnable placeholder so the CLI's ``--adapter`` plumbing
has a real import target and the test suite can exercise the argparse layer
without depending on any third-party package. It is **not** a production
adapter: ``install()`` is a no-op and ``build_agent()`` returns a callable that
does nothing inside the fixture worktree.

If you want to instrument your own agent, prefer one of the documented paths
in the README:

  - **Decorators** (``@trace_llm`` / ``@trace_tool``) — when you control the
    agent source.
  - **Manual hooks** (``record_llm_call`` / ``record_tool_call``) — when the
    seam is buried in a third-party library you cannot decorate.
  - **Runtime patches** (JSON config + ``--patch-config``) — when the target
    repo cannot be edited at all.

This file is intentionally tiny. Copy it as a starting point if you want a
one-command CLI bound to a specific target, but the runtime-patch path covers
the same ground without any new Python code.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from agent_bench.fixture import Fixture


def install() -> None:
    """No-op installer.

    A real adapter would monkey-patch its target codebase here (wrapping the
    LLM seam with ``trace_llm`` and the tool dispatcher with ``trace_tool``).
    The example adapter has no target to patch, so this is a deliberate no-op
    that exists only to satisfy the two-function adapter contract.
    """


def build_agent(
    *,
    model: str | None = None,
    max_steps: int = 12,
    timeout: int = 300,
) -> Callable[[Path, "Fixture"], None]:
    """Return a no-op ``AgentCallable``.

    The returned callable matches the ``(workdir, fixture) -> None`` shape that
    :class:`agent_bench.runner.FixtureRunner` expects. It performs no work,
    records no events, and never raises — useful as a smoke target for the
    runner pipeline and as a starting point when writing your own adapter.

    Arguments are accepted for signature parity with real adapters but are
    intentionally unused.
    """

    del model, max_steps, timeout  # silence unused-arg linters; see docstring

    def agent(workdir: Path, fixture: "Fixture") -> None:
        del workdir, fixture  # no-op body

    return agent
