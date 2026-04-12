"""TDD tests for F3 (exact token support) + F6 (import-order-safe instrumentation).

Covers acceptance criteria C14-C18, C28-C31.
All tests RED on current main; turn GREEN after seg-2 lands.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest


# ---------------------------------------------------------------------------
# F3 -- C14: usage_from callable on @trace_llm
# ---------------------------------------------------------------------------


def test_trace_llm_accepts_usage_from_parameter() -> None:
    """C14: @trace_llm(usage_from=callable) is accepted without error."""
    from agent_bench.decorators import trace_llm

    def my_usage(args, kwargs, result):
        return {"prompt_tokens": 10, "completion_tokens": 5}

    @trace_llm(usage_from=my_usage)
    def fake_llm(prompt: str) -> str:
        return "response"

    # The decorator should apply cleanly and the function should be callable.
    assert callable(fake_llm)
    # Without an active session, it should pass through.
    result = fake_llm("hello")
    assert result == "response"


def test_trace_llm_usage_from_provides_exact_tokens() -> None:
    """C14: When usage_from returns tokens, they are used as exact tokens."""
    from agent_bench.decorators import trace_llm
    from agent_bench.session import BenchmarkSession

    call_count = 0

    def my_usage(args, kwargs, result):
        nonlocal call_count
        call_count += 1
        return {"prompt_tokens": 42, "completion_tokens": 17}

    @trace_llm(usage_from=my_usage)
    def fake_llm(prompt: str) -> str:
        return "response"

    with BenchmarkSession(task_id="test_usage_from") as session:
        fake_llm("hello")

    assert call_count == 1
    assert len(session.llm_calls) == 1
    event = session.llm_calls[0]
    assert event.input_tokens == 42
    assert event.output_tokens == 17
    assert event.token_source == "exact"


# ---------------------------------------------------------------------------
# F3 -- C15: record_llm_call with exact tokens
# ---------------------------------------------------------------------------


def test_record_llm_call_accepts_exact_token_kwargs() -> None:
    """C15: record_llm_call with prompt_tokens/completion_tokens skips estimation."""
    from agent_bench.decorators import record_llm_call
    from agent_bench.session import BenchmarkSession

    with BenchmarkSession(task_id="test_exact_manual") as session:
        record_llm_call(
            prompt="hello",
            response="world",
            prompt_tokens=100,
            completion_tokens=50,
        )

    assert len(session.llm_calls) == 1
    event = session.llm_calls[0]
    assert event.input_tokens == 100
    assert event.output_tokens == 50
    assert event.total_tokens == 150
    assert event.token_source == "exact"


def test_record_llm_call_with_total_tokens() -> None:
    """C15 supplement: total_tokens kwarg is also accepted."""
    from agent_bench.decorators import record_llm_call
    from agent_bench.session import BenchmarkSession

    with BenchmarkSession(task_id="test_total") as session:
        record_llm_call(
            prompt="hello",
            response="world",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=200,
        )

    event = session.llm_calls[0]
    assert event.total_tokens == 200


# ---------------------------------------------------------------------------
# F3 -- C16: token_source="exact" field
# ---------------------------------------------------------------------------


def test_llm_call_event_has_token_source_exact_when_provided() -> None:
    """C16: LLMCallEvent.token_source is 'exact' when exact tokens supplied."""
    from agent_bench.events import LLMCallEvent

    # The LLMCallEvent constructor should accept token_source.
    event = LLMCallEvent(
        step=1,
        task_id="t1",
        model="test",
        prompt_chars=5,
        response_chars=5,
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        tokenizer="exact",
        wall_time_sec=0.1,
        returncode=0,
        token_source="exact",
    )
    assert event.token_source == "exact"


# ---------------------------------------------------------------------------
# F3 -- C17: token_source="estimated" default
# ---------------------------------------------------------------------------


def test_llm_call_event_token_source_defaults_to_estimated() -> None:
    """C17: LLMCallEvent.token_source defaults to 'estimated'."""
    from agent_bench.events import LLMCallEvent

    event = LLMCallEvent(
        step=1,
        task_id="t1",
        model="test",
        prompt_chars=5,
        response_chars=5,
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        tokenizer="chars/4",
        wall_time_sec=0.1,
        returncode=0,
    )
    assert event.token_source == "estimated"


def test_existing_estimation_preserved_without_usage_from() -> None:
    """C17: Without usage_from, @trace_llm uses count_tokens estimation."""
    from agent_bench.decorators import trace_llm
    from agent_bench.session import BenchmarkSession

    @trace_llm
    def fake_llm(prompt: str) -> str:
        return "response"

    with BenchmarkSession(task_id="test_estimated") as session:
        fake_llm("hello")

    assert len(session.llm_calls) == 1
    event = session.llm_calls[0]
    assert event.token_source == "estimated"


# ---------------------------------------------------------------------------
# F3 -- C18: token_source in to_dict
# ---------------------------------------------------------------------------


def test_token_source_appears_in_to_dict() -> None:
    """C18: token_source is included in LLMCallEvent.to_dict() output."""
    from agent_bench.events import LLMCallEvent

    event = LLMCallEvent(
        step=1,
        task_id="t1",
        model="test",
        prompt_chars=5,
        response_chars=5,
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        tokenizer="chars/4",
        wall_time_sec=0.1,
        returncode=0,
        token_source="exact",
    )
    d = event.to_dict()
    assert "token_source" in d
    assert d["token_source"] == "exact"


# ---------------------------------------------------------------------------
# F6 -- C28-C30: decorator before agent_bench import
# ---------------------------------------------------------------------------


def test_trace_llm_before_agent_bench_importable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C28-C30 regression: @trace_llm applied before agent_bench is on sys.path.

    The decorated function should still record events when a session is active.
    """
    decorated_mod = tmp_path / "my_decorated.py"
    decorated_mod.write_text(
        textwrap.dedent("""\
            from agent_bench.decorators import trace_llm

            @trace_llm
            def my_llm_call(prompt: str) -> str:
                return "response from decorated"
        """),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    import importlib

    mod = importlib.import_module("my_decorated")

    from agent_bench.session import BenchmarkSession

    with BenchmarkSession(task_id="lazy_test") as session:
        result = mod.my_llm_call("test prompt")

    assert result == "response from decorated"
    assert len(session.llm_calls) >= 1
    event = session.llm_calls[0]
    assert event.token_source == "estimated"


def test_trace_llm_no_eager_imports_at_decoration_time() -> None:
    """C28: At decoration time, decorators.py does not eagerly import heavy modules.

    After F6 lands, top-level of decorators.py should NOT have from-imports
    of agent_bench.session, agent_bench.events, or agent_bench.instrumentation._record.
    """
    import inspect
    import agent_bench.decorators as dmod

    source = inspect.getsource(dmod)

    # Collect lines before the first def/class (top-level imports area).
    top_level_lines = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("def ") or stripped.startswith("class "):
            break
        top_level_lines.append(stripped)

    top_level_text = "\n".join(top_level_lines)
    assert "from agent_bench.session import" not in top_level_text, (
        "decorators.py should not eagerly import from agent_bench.session at module level"
    )
    assert "from agent_bench.events import" not in top_level_text, (
        "decorators.py should not eagerly import from agent_bench.events at module level"
    )
    assert "from agent_bench.instrumentation._record import" not in top_level_text, (
        "decorators.py should not eagerly import from agent_bench.instrumentation._record at module level"
    )


# ---------------------------------------------------------------------------
# F6 -- C31: existing decoration unchanged
# ---------------------------------------------------------------------------


def test_existing_trace_llm_still_records_when_agent_bench_available() -> None:
    """C31: Existing decoration behavior unchanged when agent_bench is importable."""
    from agent_bench.decorators import trace_llm
    from agent_bench.session import BenchmarkSession

    @trace_llm
    def my_llm(prompt: str) -> str:
        return "ok"

    with BenchmarkSession(task_id="existing_compat") as session:
        my_llm("hello")

    assert len(session.llm_calls) == 1
    event = session.llm_calls[0]
    assert hasattr(event, "token_source")
    assert event.token_source == "estimated"
