"""Adapters bind a specific agent codebase to the agent_bench decorators.

An adapter exposes two things:

  - ``install()`` — idempotently instruments the target codebase, e.g. by
    monkey-patching its LLM seam and tool dispatcher with the
    ``trace_llm`` / ``trace_tool`` decorators. Safe to call multiple times.
  - ``build_agent(...) -> AgentCallable`` — returns a callable of shape
    ``(workdir: Path, fixture: Fixture) -> None`` that the FixtureRunner
    will invoke once per task.

The whole point of the adapter layer is that *the target codebase does not
need to import agent_bench or change a single line*. If you're starting a
new agent from scratch you can skip the adapter entirely and decorate your
functions directly.
"""
