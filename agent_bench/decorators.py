"""The public decorator API: @trace_llm, @trace_tool, @benchmark_task.

Design goals
------------
1. When no ``BenchmarkSession`` is active, a decorated function behaves exactly
   like the undecorated one — no recording, no allocations beyond an ``is None``
   check.
2. A single wrapped function can serve both sync and normal cases; async is not
   covered by this first pass (most agent loops are sync-driven even if the
   underlying HTTP call is async).
3. The decorators stay agnostic about argument shapes. A caller that doesn't
   fit the defaults can supply ``prompt_from``, ``response_from``, or
   ``name_from`` as callables over ``(args, kwargs, result)``.
4. Codebases whose seams are awkward to decorate can instead call
   ``record_llm_call()`` / ``record_tool_call()`` imperatively from anywhere
   inside a session.
5. All imports of session/events/_record/tokens are lazy (call-time only) so
   decorators can be applied before agent_bench is fully importable (F6).
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable


_Extractor = Callable[[tuple, dict, Any], Any]


# -------- default extractors ------------------------------------------------


def _default_prompt_from(args: tuple, kwargs: dict, _result: Any) -> str:
    if "prompt" in kwargs:
        return str(kwargs["prompt"] or "")
    if args:
        first = args[0]
        if isinstance(first, str):
            return first
        if isinstance(first, list):
            # List of chat messages — stringify to measure length.
            parts: list[str] = []
            for m in first:
                if isinstance(m, dict):
                    parts.append(str(m.get("content", "")))
            return "\n".join(parts)
    return ""


def _default_response_from(_args: tuple, _kwargs: dict, result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    # Duck-type common shapes: LLMResult(stdout=...), openai chat (.content).
    for attr in ("stdout", "content", "text", "response"):
        value = getattr(result, attr, None)
        if isinstance(value, str):
            return value
    if isinstance(result, dict):
        for key in ("content", "text", "stdout", "response"):
            value = result.get(key)
            if isinstance(value, str):
                return value
    return str(result)


def _default_returncode_from(_args: tuple, _kwargs: dict, result: Any) -> int:
    if hasattr(result, "returncode"):
        try:
            return int(getattr(result, "returncode"))
        except Exception:
            return 0
    return 0


def _default_tool_name_from(args: tuple, kwargs: dict, _result: Any) -> str:
    if "name" in kwargs:
        return str(kwargs["name"])
    if "action" in kwargs:
        first = kwargs["action"]
    elif args:
        first = args[0]
    else:
        return "unknown"
    if isinstance(first, dict):
        for key in ("action", "kind", "name", "tool"):
            if key in first:
                return str(first[key])
        return "unknown"
    if isinstance(first, str):
        return first
    return type(first).__name__


def _default_tool_args_repr(args: tuple, kwargs: dict, _result: Any) -> str:
    try:
        first = args[0] if args else kwargs.get("action") or kwargs.get("name") or {}
        if isinstance(first, dict):
            keys = ",".join(sorted(str(k) for k in first.keys() if k not in ("action", "kind")))
            return f"{{{keys}}}" if keys else "{}"
        return type(first).__name__
    except Exception:
        return "?"


def _default_tool_result_str(_args: tuple, _kwargs: dict, result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    return str(result)


# -------- trace_llm ---------------------------------------------------------


def trace_llm(
    _func: Callable | None = None,
    *,
    model_from: _Extractor | None = None,
    prompt_from: _Extractor = _default_prompt_from,
    response_from: _Extractor = _default_response_from,
    returncode_from: _Extractor = _default_returncode_from,
    tokenizer_hint: str = "",
    usage_from: Callable | None = None,
) -> Callable:
    """Decorator that records every call as an ``LLMCallEvent``.

    Usage::

        @trace_llm
        def run_prompt(prompt, *, model, ...) -> LLMResult: ...

    For non-standard shapes, pass explicit extractors::

        @trace_llm(prompt_from=lambda a, k, r: k["messages"][-1]["content"])
        def chat(messages, model): ...

    When ``usage_from`` is provided, it is called with ``(args, kwargs, result)``
    after the wrapped function returns. If it returns a dict with
    ``prompt_tokens`` and ``completion_tokens``, those exact values are used
    instead of the count_tokens estimation.
    """

    def decorate(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Lazy imports at call time (F6: import-order-safe decorators).
            from agent_bench.instrumentation._record import build_and_record_llm
            from agent_bench.session import current_session

            session = current_session()
            if session is None:
                return func(*args, **kwargs)

            started = time.monotonic()
            error = ""
            result: Any = None
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                elapsed = time.monotonic() - started
                prompt_text = prompt_from(args, kwargs, result) or ""
                response_text = response_from(args, kwargs, result) or ""
                if model_from is not None:
                    model = str(model_from(args, kwargs, result) or "")
                else:
                    model = str(kwargs.get("model") or session.model or "")
                hint = tokenizer_hint or model
                returncode = (
                    returncode_from(args, kwargs, result)
                    if result is not None
                    else (1 if error else 0)
                )

                # F3: exact tokens from usage_from callable
                exact_kwargs: dict[str, Any] = {}
                if usage_from is not None:
                    try:
                        usage = usage_from(args, kwargs, result)
                        if isinstance(usage, dict) and "prompt_tokens" in usage and "completion_tokens" in usage:
                            exact_kwargs["prompt_tokens"] = int(usage["prompt_tokens"])
                            exact_kwargs["completion_tokens"] = int(usage["completion_tokens"])
                            exact_kwargs["token_source"] = "exact"
                    except Exception:
                        pass

                build_and_record_llm(
                    session,
                    prompt_text=prompt_text,
                    response_text=response_text,
                    model=hint,
                    elapsed=elapsed,
                    error=error,
                    returncode=returncode,
                    **exact_kwargs,
                )

        return wrapper

    if _func is not None and callable(_func):
        return decorate(_func)
    return decorate


# -------- trace_tool --------------------------------------------------------


def trace_tool(
    _func: Callable | None = None,
    *,
    name_from: _Extractor = _default_tool_name_from,
    args_repr_from: _Extractor = _default_tool_args_repr,
    result_from: _Extractor = _default_tool_result_str,
    ok_from: _Extractor | None = None,
) -> Callable:
    """Decorator that records every call as a ``ToolCallEvent``.

    Usage::

        @trace_tool
        def _execute_action(action, *, root, subprocess_module) -> str: ...

    ``name_from`` defaults to reading ``action["action"]`` or the first
    positional kwarg. Override it if your dispatcher is shaped differently.
    """

    def decorate(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Lazy imports at call time (F6).
            from agent_bench.instrumentation._record import build_and_record_tool
            from agent_bench.session import current_session

            session = current_session()
            if session is None:
                return func(*args, **kwargs)

            started = time.monotonic()
            result: Any = None
            error = ""
            ok = True
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                ok = False
                raise
            finally:
                elapsed = time.monotonic() - started
                name = str(name_from(args, kwargs, result) or "unknown")
                args_repr = str(args_repr_from(args, kwargs, result) or "")
                result_str = (
                    result_from(args, kwargs, result) if result is not None else ""
                )
                if ok_from is not None:
                    ok = bool(ok_from(args, kwargs, result))
                build_and_record_tool(
                    session,
                    name=name,
                    args_repr=args_repr,
                    result_str=result_str if isinstance(result_str, str) else str(result_str),
                    elapsed=elapsed,
                    ok=ok and not error,
                    error=error,
                )

        return wrapper

    if _func is not None and callable(_func):
        return decorate(_func)
    return decorate


# -------- benchmark_task ----------------------------------------------------


def benchmark_task(task_id: str) -> Callable:
    """Decorator that opens a ``BenchmarkSession`` for the duration of a call.

    Useful for ad-hoc measurement outside of a ``FixtureRunner``::

        @benchmark_task("debug_session")
        def try_a_thing():
            my_agent.solve(...)
    """

    def decorate(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            from agent_bench.session import BenchmarkSession

            with BenchmarkSession(task_id=task_id) as session:
                try:
                    return func(*args, **kwargs), session
                except Exception:
                    raise

        return wrapper

    return decorate


# -------- manual recording (escape hatch) -----------------------------------


def record_llm_call(
    *,
    prompt: str,
    response: str,
    model: str = "",
    wall_time_sec: float = 0.0,
    returncode: int = 0,
    error: str = "",
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    token_source: str | None = None,
) -> None:
    """Record an LLM call from an existing instrumented codebase.

    Use this when decorating the seam isn't practical (e.g. the LLM call
    happens inside a third-party library you can't easily wrap).

    When ``prompt_tokens`` and ``completion_tokens`` are provided, they are
    used directly (with ``token_source="exact"``) and count_tokens estimation
    is skipped.
    """
    from agent_bench.events import LLMCallEvent
    from agent_bench.session import current_session
    from agent_bench.tokens import count_tokens

    session = current_session()
    if session is None:
        return

    if prompt_tokens is not None and completion_tokens is not None:
        in_tokens = prompt_tokens
        out_tokens = completion_tokens
        computed_total = total_tokens if total_tokens is not None else (in_tokens + out_tokens)
        tokenizer = "exact"
        source = token_source or "exact"
    else:
        in_tokens, tokenizer = count_tokens(prompt, model_hint=model or session.model)
        out_tokens, _ = count_tokens(response, model_hint=model or session.model)
        computed_total = in_tokens + out_tokens
        source = token_source or "estimated"

    session.record_llm(
        LLMCallEvent(
            step=session.next_step(),
            task_id=session.task_id,
            model=model or session.model,
            prompt_chars=len(prompt or ""),
            response_chars=len(response or ""),
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=computed_total,
            tokenizer=tokenizer,
            wall_time_sec=wall_time_sec,
            returncode=returncode,
            error=error,
            token_source=source,
        )
    )


def record_tool_call(
    *,
    name: str,
    args_repr: str = "",
    result: str = "",
    wall_time_sec: float = 0.0,
    ok: bool = True,
    error: str = "",
) -> None:
    """Record a tool call from an existing instrumented codebase."""
    from agent_bench.events import ToolCallEvent
    from agent_bench.session import current_session

    session = current_session()
    if session is None:
        return
    session.record_tool(
        ToolCallEvent(
            step=session._step,
            task_id=session.task_id,
            name=name,
            args_repr=args_repr,
            result_chars=len(result or ""),
            wall_time_sec=wall_time_sec,
            ok=ok,
            error=error,
        )
    )
