"""Core tracing and monkeypatch helpers for benchmarking untouched codebases.

traced() is session-first: when a BenchmarkSession is active it records
canonical LLMCallEvent/ToolCallEvent via the shared recorder helpers. When
no session is active and a trace_file was supplied, it writes a size-only
debug JSON event. Otherwise it is a no-op wrapper.
"""

from __future__ import annotations

import functools
import importlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent_bench.instrumentation._record import build_and_record_llm, build_and_record_tool
from agent_bench.session import current_session


Extractor = Callable[[Any], "dict[str, int] | None"]


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _write_debug_event(trace_file: Path, event: dict) -> None:
    """Append a debug JSONL event (sizes + short error strings only)."""
    _ensure_parent(trace_file)
    with trace_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


# -------- SDK usage extractors ---------------------------------------------


def _extract_openai_usage(result: Any) -> "dict[str, int] | None":
    usage = getattr(result, "usage", None)
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    if prompt_tokens is None or completion_tokens is None:
        return None
    total = total_tokens if total_tokens is not None else int(prompt_tokens) + int(completion_tokens)
    return {
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(total),
    }


def _extract_anthropic_usage(result: Any) -> "dict[str, int] | None":
    usage = getattr(result, "usage", None)
    if usage is None:
        input_tokens = getattr(result, "input_tokens", None)
        output_tokens = getattr(result, "output_tokens", None)
    else:
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
    if input_tokens is None or output_tokens is None:
        return None
    return {
        "prompt_tokens": int(input_tokens),
        "completion_tokens": int(output_tokens),
        "total_tokens": int(input_tokens) + int(output_tokens),
    }


def _extract_generic_dict_usage(result: Any) -> "dict[str, int] | None":
    if not isinstance(result, dict):
        return None
    usage = result.get("usage", result)
    if not isinstance(usage, dict):
        return None
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return None
    total = usage.get("total_tokens")
    if total is None:
        total = int(usage["prompt_tokens"]) + int(usage["completion_tokens"])
    return {
        "prompt_tokens": int(usage["prompt_tokens"]),
        "completion_tokens": int(usage["completion_tokens"]),
        "total_tokens": int(total),
    }


_EXTRACTORS: "dict[str, Extractor]" = {
    "openai": _extract_openai_usage,
    "anthropic": _extract_anthropic_usage,
    "generic_dict": _extract_generic_dict_usage,
}


# -------- default prompt/response extractors -------------------------------
# NOTE: these are duplicated from agent_bench.decorators to avoid a circular
# import. decorators.py imports from _record.py; _record.py does not import
# from core.py, so importing the helpers from decorators here would create a
# fragile circular path. The bodies are short and stable.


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


def _resolve_prompt(args, kwargs, result, prompt_arg):
    if isinstance(prompt_arg, str):
        if prompt_arg in kwargs:
            return str(kwargs[prompt_arg] or "")
    elif isinstance(prompt_arg, int):
        if 0 <= prompt_arg < len(args):
            return str(args[prompt_arg] or "")
    return _default_prompt_from(args, kwargs, result)


def _resolve_response(result, response_from):
    if isinstance(response_from, str) and result is not None:
        value = getattr(result, response_from, None)
        if isinstance(value, str):
            return value
        if isinstance(result, dict) and response_from in result:
            return str(result[response_from] or "")
    return _default_response_from((), {}, result)


# -------- traced() ----------------------------------------------------------


def traced(
    name: str,
    *,
    trace_file: "str | Path | None" = None,
    usage_extractor: "str | None" = None,
    event_type: "str | None" = None,
    prompt_arg: "str | int | None" = None,
    response_from: "str | None" = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap a function so it is recorded via the active session or a debug file.

    When a :class:`BenchmarkSession` is active and ``event_type`` is ``"llm"``
    or ``"tool"``, the wrapper delegates to the shared recorder helpers
    (:func:`build_and_record_llm` / :func:`build_and_record_tool`). When no
    session is active and ``trace_file`` is set, a debug JSONL event with
    only sizes and short error strings is appended. Otherwise the wrapper is
    a no-op beyond the original call.
    """

    extractor = _EXTRACTORS.get(usage_extractor or "")
    path = Path(trace_file) if trace_file else None
    sdk_tag = f"sdk:{usage_extractor}" if extractor else None

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            started = time.monotonic()
            result: Any = None
            error = ""
            exc_to_raise: "BaseException | None" = None
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                exc_to_raise = exc
            elapsed = time.monotonic() - started

            try:
                session = current_session()
                if session is not None and event_type == "llm":
                    prompt_text = (
                        _resolve_prompt(args, kwargs, result, prompt_arg)
                        if error == ""
                        else ""
                    )
                    response_text = (
                        _resolve_response(result, response_from)
                        if error == ""
                        else ""
                    )
                    model = str(kwargs.get("model") or getattr(session, "model", "") or "")
                    override = extractor(result) if (extractor and error == "") else None
                    build_and_record_llm(
                        session,
                        prompt_text=prompt_text,
                        response_text=response_text,
                        model=model,
                        elapsed=elapsed,
                        error=error,
                        returncode=0 if error == "" else 1,
                        extra={"traced_name": name},
                        sdk_override=override,
                        sdk_tokenizer_tag=sdk_tag if override else None,
                    )
                elif session is not None and event_type == "tool":
                    build_and_record_tool(
                        session,
                        name=name,
                        args_repr="",
                        result_str=(
                            ""
                            if error
                            else (str(result) if result is not None else "")
                        ),
                        elapsed=elapsed,
                        ok=(error == ""),
                        error=error,
                        extra={"traced_name": name},
                    )
                elif path is not None:
                    event: dict[str, Any] = {
                        "name": name,
                        "ok": error == "",
                        "duration_seconds": round(elapsed, 6),
                    }
                    if event_type:
                        event["event_type"] = event_type
                    if error:
                        event["error"] = error
                        event["error_type"] = (
                            type(exc_to_raise).__name__ if exc_to_raise else ""
                        )
                    else:
                        response_text = _resolve_response(result, response_from)
                        event["result_chars"] = (
                            len(response_text) if isinstance(response_text, str) else 0
                        )
                    _write_debug_event(path, event)
            except Exception:  # pragma: no cover — never let instrumentation break the agent
                pass

            if exc_to_raise is not None:
                raise exc_to_raise
            return result

        return wrapper

    return decorator


# -------- patch handles and atomic apply_patch_specs -----------------------


@dataclass
class PatchHandle:
    """Handle holding a flat list of ``(owner, attr_name, original)`` rebinds.

    :meth:`restore` iterates the rebinds in reverse so that nested patches
    unwind in the inverse order they were applied.
    """

    rebinds: list = field(default_factory=list)
    wrapped: Any = None

    def restore(self) -> None:
        for owner, attr_name, original in reversed(self.rebinds):
            try:
                setattr(owner, attr_name, original)
            except Exception:
                pass


def _resolve_target(target: str) -> tuple:
    if ":" not in target:
        raise ValueError("patch target must use 'module.path:attr.chain' format")
    module_name, attr_chain = target.split(":", 1)
    module = importlib.import_module(module_name)
    owner: Any = module
    parts = [part for part in attr_chain.split(".") if part]
    if not parts:
        raise ValueError(f"invalid patch target: {target}")
    for part in parts[:-1]:
        owner = getattr(owner, part)
    attr_name = parts[-1]
    return owner, attr_name, getattr(owner, attr_name)


def _collect_rebind_targets(owner: Any, attr_name: str, original: Any) -> list:
    """Walk ``sys.modules`` once to find every module-level alias of ``original``.

    Returns a list of ``(owner_or_module, attr_name, original)`` tuples
    including the canonical owner as the first entry. The snapshot of
    ``sys.modules.values()`` is taken once up front to avoid concurrent-import
    races mutating the dict during iteration.
    """
    rebinds: list = [(owner, attr_name, original)]
    seen = {id(owner)}
    for mod in list(sys.modules.values()):
        if mod is None or id(mod) in seen:
            continue
        try:
            current = getattr(mod, attr_name, None)
        except Exception:
            continue
        if current is original:
            rebinds.append((mod, attr_name, original))
            seen.add(id(mod))
    return rebinds


def load_patch_specs(path: "str | Path") -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        items = data.get("patches", [])
    else:
        items = data
    if not isinstance(items, list):
        raise ValueError("patch config must contain a list of patches")
    return [item for item in items if isinstance(item, dict)]


def apply_patch_specs(
    specs: list,
    *,
    trace_file: "str | Path | None" = None,
) -> list:
    """Apply a batch of :class:`PatchSpec` dicts atomically.

    Pass 1 resolves every spec (importing modules and walking attribute
    chains) before any mutation happens, so a typo in the last spec does not
    leave the process half-patched. Pass 2 wraps each target via
    :func:`traced`, walks ``sys.modules`` for alias rebinds, and records the
    rebinds on a :class:`PatchHandle`. If any spec fails mid-apply, every
    rebind performed so far is rolled back in reverse order before the
    exception propagates.
    """

    # Pass 1: resolve every spec before mutating anything.
    resolved: list = []
    for spec in specs:
        target = str(spec["target"])
        owner, attr_name, original = _resolve_target(target)
        resolved.append((spec, owner, attr_name, original))

    handles: list = []
    applied: list = []
    try:
        for spec, owner, attr_name, original in resolved:
            wrapped = traced(
                str(spec.get("name", spec["target"])),
                trace_file=trace_file,
                usage_extractor=spec.get("usage_extractor"),
                event_type=spec.get("event_type"),
                prompt_arg=spec.get("prompt_arg"),
                response_from=spec.get("response_from"),
            )(original)
            rebinds = _collect_rebind_targets(owner, attr_name, original)
            for mod, bind_name, orig in rebinds:
                setattr(mod, bind_name, wrapped)
                applied.append((mod, bind_name, orig))
            handles.append(PatchHandle(rebinds=list(rebinds), wrapped=wrapped))
        return handles
    except Exception:
        for mod, bind_name, orig in reversed(applied):
            try:
                setattr(mod, bind_name, orig)
            except Exception:
                pass
        raise


def read_trace_events(path: "str | Path") -> list:
    trace_path = Path(path)
    if not trace_path.exists():
        return []
    events: list = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if isinstance(item, dict):
            events.append(item)
    return events
