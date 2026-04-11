"""Adapters bind a specific agent codebase to the agent_bench decorators.

An adapter exposes two things:

  - ``install()`` — **REQUIRED** if the adapter patches anything (e.g.
    monkey-patches the target codebase's LLM seam or tool dispatcher with
    the ``trace_llm`` / ``trace_tool`` decorators). The ``agent-bench run``
    CLI (``agent_bench.cli._cmd_run``) calls ``install()`` exactly once per
    process, before the first ``build_agent(...)`` call or runpy invocation.
    Authors MUST make ``install()`` idempotent: users may invoke the CLI
    multiple times within a single Python process (pytest sessions,
    interactive REPL, long-lived orchestrators), so calling ``install()``
    more than once must be safe and must not re-wrap already-patched seams.
  - ``build_agent(...) -> AgentCallable`` — returns a callable of shape
    ``(workdir: Path, fixture: Fixture) -> None`` that the FixtureRunner
    will invoke once per task.

The whole point of the adapter layer is that *the target codebase does not
need to import agent_bench or change a single line*. If you're starting a
new agent from scratch you can skip the adapter entirely and decorate your
functions directly.
"""
