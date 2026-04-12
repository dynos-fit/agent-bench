"""Shared recorder helpers for instrumentation.

Single source of truth for how session events are built and recorded. Both
``@trace_llm`` / ``@trace_tool`` in :mod:`agent_bench.decorators` and the
rewritten ``traced()`` in :mod:`agent_bench.instrumentation.core` delegate
to the helpers defined here so that the recording semantics (step numbering,
tokenizer tagging, defensive error handling) stay identical across the two
entry points.

The ``session`` parameter is duck-typed on purpose — the helpers only rely on
the small subset of the :class:`agent_bench.session.BenchmarkSession` surface
that the decorators already use: ``session.next_step()``, ``session.task_id``,
``session.model``, ``session.record_llm(event)``, ``session.record_tool(event)``
and the internal ``session._step`` counter used to piggyback tool events on
the current LLM step.
"""

from __future__ import annotations

from agent_bench.events import LLMCallEvent, ToolCallEvent
from agent_bench.tokens import count_tokens


def build_and_record_llm(
    session,
    *,
    prompt_text: str,
    response_text: str,
    model: str,
    elapsed: float,
    error: str,
    returncode: int,
    extra: dict | None = None,
    sdk_override: dict | None = None,
    sdk_tokenizer_tag: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    token_source: str | None = None,
) -> None:
    """Build an :class:`LLMCallEvent` and record it on ``session``.

    Mirrors the finally-block of ``trace_llm.wrapper`` (see
    ``agent_bench/decorators.py``) so both the decorator path and the
    ``traced()`` monkey-patch path produce events that are structurally
    identical.

    If ``sdk_override`` is provided, the helper uses the SDK-reported token
    counts (``prompt_tokens`` / ``completion_tokens``) instead of the
    heuristic counts from :func:`count_tokens`. In that case, passing
    ``sdk_tokenizer_tag`` (e.g. ``"sdk:openai"``) lets the caller label the
    tokenizer source so downstream metrics can distinguish SDK-provided
    counts from estimated ones.

    The entire body is wrapped in a defensive ``try/except`` — a failing
    tracer must never break the agent; on failure a degraded event with
    ``tokenizer="error"`` and zeroed counts is recorded instead.
    """

    try:
        resolved_source = "estimated"

        if prompt_tokens is not None and completion_tokens is not None:
            # F3: exact tokens provided by caller (usage_from or direct kwargs).
            in_tokens = prompt_tokens
            out_tokens = completion_tokens
            tokenizer = "exact"
            resolved_source = token_source or "exact"
        else:
            in_tokens, tokenizer = count_tokens(prompt_text, model_hint=model)
            out_tokens, _ = count_tokens(response_text, model_hint=model)
            resolved_source = token_source or "estimated"

            if sdk_override is not None:
                in_tokens = int(sdk_override.get("prompt_tokens", in_tokens))
                out_tokens = int(sdk_override.get("completion_tokens", out_tokens))
                if sdk_tokenizer_tag is not None:
                    tokenizer = sdk_tokenizer_tag

        event = LLMCallEvent(
            step=session.next_step(),
            task_id=session.task_id,
            model=model,
            prompt_chars=len(prompt_text),
            response_chars=len(response_text),
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=in_tokens + out_tokens,
            tokenizer=tokenizer,
            wall_time_sec=elapsed,
            returncode=returncode,
            error=error,
            token_source=resolved_source,
            extra=extra or {},
        )
        session.record_llm(event)
    except Exception as record_exc:  # pragma: no cover - defensive
        # Never let instrumentation break the agent. Record a degraded event
        # so the downstream metrics code still sees *something* for this step.
        try:
            session.record_llm(
                LLMCallEvent(
                    step=session.next_step(),
                    task_id=session.task_id,
                    model=str(model or ""),
                    prompt_chars=0,
                    response_chars=0,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    tokenizer="error",
                    wall_time_sec=elapsed,
                    returncode=1,
                    error=f"tracer_error: {record_exc}",
                    extra=extra or {},
                )
            )
        except Exception:  # pragma: no cover - doubly defensive
            pass


def build_and_record_tool(
    session,
    *,
    name: str,
    args_repr: str,
    result_str: str,
    elapsed: float,
    ok: bool,
    error: str,
    extra: dict | None = None,
) -> None:
    """Build a :class:`ToolCallEvent` and record it on ``session``.

    Mirrors the finally-block of ``trace_tool.wrapper`` (see
    ``agent_bench/decorators.py``). The event intentionally piggybacks on
    the current LLM step (``session._step``) rather than advancing the
    counter, so a tool call is attributed to the LLM turn that requested it.

    Defensive: any exception raised while building or recording the event is
    swallowed so that instrumentation cannot break the wrapped tool.
    """

    try:
        event = ToolCallEvent(
            step=session._step,  # piggyback on the current LLM step
            task_id=session.task_id,
            name=name,
            args_repr=args_repr,
            result_chars=len(result_str),
            wall_time_sec=elapsed,
            ok=ok and not error,
            error=error,
            extra=extra or {},
        )
        session.record_tool(event)
    except Exception:  # pragma: no cover - defensive
        pass
