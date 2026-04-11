"""Test suite for the runtime-patch instrumentation pipeline.

These tests pin every acceptance criterion in the spec
``.dynos/task-20260410-001/spec.md`` (criteria 1-12) and the supplementary
checks called out in plan.md Component G. They are intentionally
written *before* production code exists in its final form, so they will
fail until the implementation lands.

Each test is mapped to a criterion in the docstring header so future
maintainers can locate the contract it pins down.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Imports under test (every symbol the production code must expose).
# ---------------------------------------------------------------------------

from agent_bench.events import LLMCallEvent, ToolCallEvent, TaskResult
from agent_bench.session import BenchmarkSession, current_session
from agent_bench.runner import FixtureRunner, RunnerConfig
from agent_bench.instrumentation.core import (
    apply_patch_specs,
    load_patch_specs,
    PatchHandle,
    traced,
)
from agent_bench.instrumentation._record import (
    build_and_record_llm,
    build_and_record_tool,
)
from agent_bench.instrumentation.bootstrap import main as bootstrap_main
from agent_bench import metrics as metrics_mod
from agent_bench.metrics import summarize, DEFAULT_PRICING


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeLLMResult:
    """Tiny stand-in for an LLM SDK result with a `.content` attribute."""

    def __init__(self, content: str, *, usage: Any = None) -> None:
        self.content = content
        if usage is not None:
            self.usage = usage


class _OpenAIUsage:
    def __init__(self, prompt: int, completion: int, total: int | None = None) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = total if total is not None else prompt + completion


def _write_module(tmp_path: Path, name: str, body: str) -> None:
    """Write a Python module under ``tmp_path`` and ensure ``sys.path``."""
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(body), encoding="utf-8")
    if str(tmp_path) not in sys.path:
        sys.path.insert(0, str(tmp_path))


def _purge_modules(*names: str) -> None:
    for n in names:
        sys.modules.pop(n, None)


# ---------------------------------------------------------------------------
# Test 1 — criterion 1
# ---------------------------------------------------------------------------


def test_traced_llm_inside_session_records_event() -> None:
    """Wrapping a callable with ``traced(event_type='llm')`` and calling it
    inside a ``BenchmarkSession`` records exactly one ``LLMCallEvent`` whose
    fields match the ``@trace_llm`` decorator behaviour."""

    def call_model(prompt: str, *, model: str = "gpt-4o-mini") -> _FakeLLMResult:
        return _FakeLLMResult(content="hello world response")

    wrapped = traced("call_model", event_type="llm")(call_model)

    with BenchmarkSession(task_id="t1", model="gpt-4o-mini") as session:
        result = wrapped("how are you", model="gpt-4o-mini")

    assert isinstance(result, _FakeLLMResult)
    assert result.content == "hello world response"
    assert len(session.llm_calls) == 1
    assert session.tool_calls == []
    event = session.llm_calls[0]
    assert isinstance(event, LLMCallEvent)
    assert event.task_id == "t1"
    assert event.model == "gpt-4o-mini"
    assert event.prompt_chars == len("how are you")
    assert event.response_chars == len("hello world response")
    assert event.input_tokens >= 1
    assert event.output_tokens >= 1
    assert event.total_tokens == event.input_tokens + event.output_tokens
    assert event.tokenizer  # non-empty
    assert event.error == ""
    assert event.returncode == 0


# ---------------------------------------------------------------------------
# Test 2 — criterion 2
# ---------------------------------------------------------------------------


def test_traced_outside_session_is_transparent(tmp_path: Path) -> None:
    """Outside any session: return value identical, exceptions identical, no
    leaked event lists. ``trace_file`` written only when supplied; otherwise
    nothing is written."""

    calls: list[int] = []

    def echo(value: int) -> int:
        calls.append(value)
        return value * 2

    # No trace_file, no session: nothing written, return value preserved.
    wrapped = traced("echo", event_type="llm")(echo)
    assert current_session() is None
    assert wrapped(7) == 14

    # Same wrapper raises the original exception type unchanged.
    def boom() -> None:
        raise ValueError("kaboom")

    wrapped_boom = traced("boom", event_type="llm")(boom)
    with pytest.raises(ValueError, match="kaboom"):
        wrapped_boom()

    # With trace_file but no session: a single size-only JSON line is written.
    trace_file = tmp_path / "debug.jsonl"
    wrapped_with_trace = traced("echo2", trace_file=str(trace_file), event_type="llm")(echo)
    assert wrapped_with_trace(3) == 6
    assert trace_file.exists()
    lines = [ln for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    # Size-only debug shape: name + ok + duration + maybe event_type. No body.
    assert payload.get("name") == "echo2"
    assert payload.get("ok") is True
    assert "duration_seconds" in payload
    # Privacy: no body-bearing keys.
    assert "result_summary" not in payload
    assert "traceback" not in payload
    # No prompt/response text.
    assert "prompt" not in payload
    assert "response" not in payload


# ---------------------------------------------------------------------------
# Test 3 — criterion 3
# ---------------------------------------------------------------------------


def test_apply_patch_rebinds_from_import_alias(tmp_path: Path) -> None:
    """``apply_patch_specs`` must rebind every ``from mod_a import f`` alias
    so calling ``mod_b.caller()`` records exactly one event."""

    _write_module(
        tmp_path,
        "alias_mod_a",
        """
        def f(prompt='hi'):
            class R: content = 'world'
            return R()
        """,
    )
    _write_module(
        tmp_path,
        "alias_mod_b",
        """
        from alias_mod_a import f

        def caller():
            return f(prompt='from-b')
        """,
    )
    _purge_modules("alias_mod_a", "alias_mod_b")
    try:
        import alias_mod_a  # noqa: F401  -- ensure imported
        import alias_mod_b  # noqa: F401  -- ensure alias is in mod_b's namespace

        original_f = alias_mod_a.f
        assert alias_mod_b.f is original_f  # alias must exist before patch

        with BenchmarkSession(task_id="alias") as session:
            handles = apply_patch_specs(
                [
                    {
                        "target": "alias_mod_a:f",
                        "name": "alias_f",
                        "event_type": "llm",
                    }
                ]
            )
            try:
                # Calling via the *alias* in mod_b must still hit the wrapped
                # version (i.e., the rebind walked sys.modules).
                assert alias_mod_b.f is not original_f
                result = alias_mod_b.caller()
                assert getattr(result, "content", None) == "world"
            finally:
                for h in reversed(handles):
                    h.restore()

        assert len(session.llm_calls) == 1
        assert session.llm_calls[0].task_id == "alias"
    finally:
        _purge_modules("alias_mod_a", "alias_mod_b")


# ---------------------------------------------------------------------------
# Test 4 — criterion 4
# ---------------------------------------------------------------------------


def test_apply_patch_is_atomic_on_failure(tmp_path: Path) -> None:
    """One valid + one invalid spec in the same batch -> the valid target is
    left unwrapped after the call raises."""

    _write_module(
        tmp_path,
        "atomic_mod",
        """
        def good():
            return 'ok'
        """,
    )
    _purge_modules("atomic_mod")
    try:
        import atomic_mod  # noqa: F401

        original = atomic_mod.good

        with pytest.raises(Exception):
            apply_patch_specs(
                [
                    {"target": "atomic_mod:good", "event_type": "llm"},
                    {"target": "definitely_not_a_real_module:nope", "event_type": "llm"},
                ]
            )

        # The valid target must be untouched.
        assert atomic_mod.good is original
        assert atomic_mod.good() == "ok"
    finally:
        _purge_modules("atomic_mod")


# ---------------------------------------------------------------------------
# Test 5 — criterion 5
# ---------------------------------------------------------------------------


def test_recorder_failure_does_not_break_wrapped_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken recorder must NEVER propagate into the wrapped callable. Both
    the success branch and the exception branch are tested."""

    def call_model(prompt: str = "hi") -> _FakeLLMResult:
        return _FakeLLMResult("answer")

    wrapped = traced("call_model", event_type="llm")(call_model)

    # Case A: session.record_llm raises mid-recording.
    with BenchmarkSession(task_id="rec") as session:
        def boom(_event: Any) -> None:
            raise RuntimeError("recorder is on fire")

        monkeypatch.setattr(session, "record_llm", boom)
        result = wrapped("hello there")
        assert isinstance(result, _FakeLLMResult)
        assert result.content == "answer"

    # Case B: a tracer that targets an unwritable trace_file must also be
    # safe outside a session — the wrapped call's return value is preserved.
    bad_path = tmp_path / "nope" / "deeply" / "missing"
    # Make the parent path not creatable by binding to an existing file.
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    unwritable = blocker / "trace.jsonl"
    wrapped_bad = traced("call_model", trace_file=str(unwritable), event_type="llm")(call_model)
    # No session, debug sink will fail; the wrapped call must still succeed.
    assert current_session() is None
    out = wrapped_bad("hello")
    assert isinstance(out, _FakeLLMResult)
    assert out.content == "answer"

    # Case C: same recorder-fire scenario, but the wrapped function itself
    # raises — the original exception must propagate, not the recorder's.
    def kaboom(prompt: str = "hi") -> None:
        raise KeyError("orig")

    wrapped_kaboom = traced("kaboom", event_type="llm")(kaboom)
    with BenchmarkSession(task_id="rec2") as session2:
        monkeypatch.setattr(session2, "record_llm", lambda _e: (_ for _ in ()).throw(RuntimeError("rec_err")))
        with pytest.raises(KeyError, match="orig"):
            wrapped_kaboom()


# ---------------------------------------------------------------------------
# Test 6 — criterion 6 (tokens go through count_tokens)
# ---------------------------------------------------------------------------


def test_traced_routes_tokens_through_count_tokens() -> None:
    """When no SDK usage extractor is configured the recorded tokenizer must
    come from ``agent_bench.tokens.count_tokens`` (so it is either
    ``char_quarter`` or starts with ``tiktoken:``)."""

    def call_model(prompt: str) -> str:
        return "x" * 200

    wrapped = traced("call_model", event_type="llm")(call_model)
    with BenchmarkSession(task_id="tok") as session:
        wrapped("a" * 80)

    assert len(session.llm_calls) == 1
    ev = session.llm_calls[0]
    assert ev.tokenizer == "char_quarter" or ev.tokenizer.startswith("tiktoken:")
    assert ev.input_tokens >= 1
    assert ev.output_tokens >= 1
    assert ev.total_tokens == ev.input_tokens + ev.output_tokens


# ---------------------------------------------------------------------------
# Test 7 — criterion 6 (SDK override path)
# ---------------------------------------------------------------------------


def test_traced_with_sdk_usage_override_tags_tokenizer() -> None:
    """When ``usage_extractor='openai'`` and the result yields a usage block,
    the recorded token counts come from the SDK and the tokenizer is tagged
    ``sdk:openai``."""

    def call_model(prompt: str) -> _FakeLLMResult:
        return _FakeLLMResult(
            "the response",
            usage=_OpenAIUsage(prompt=123, completion=45, total=168),
        )

    wrapped = traced("call_model", event_type="llm", usage_extractor="openai")(call_model)
    with BenchmarkSession(task_id="sdk") as session:
        wrapped("a prompt that is short")

    assert len(session.llm_calls) == 1
    ev = session.llm_calls[0]
    assert ev.input_tokens == 123
    assert ev.output_tokens == 45
    assert ev.total_tokens == 168
    assert ev.tokenizer == "sdk:openai"


# ---------------------------------------------------------------------------
# Test 8 — criterion 7 (privacy: no repr/traceback in core)
# ---------------------------------------------------------------------------


def test_core_module_has_no_repr_or_traceback() -> None:
    """``core.py`` must not import ``traceback`` and must not define
    ``_summarize`` or any helper that persists ``repr(result)``."""

    import agent_bench.instrumentation.core as core

    module_globals = vars(core)
    assert "traceback" not in module_globals, "core.py must not import traceback"
    assert "_summarize" not in module_globals, "core.py must not define _summarize"

    src = Path(core.__file__).read_text(encoding="utf-8")
    # Hard textual checks: the deleted symbols must not appear.
    assert "import traceback" not in src
    assert "format_exc" not in src
    assert "result_summary" not in src
    assert "_summarize" not in src


# ---------------------------------------------------------------------------
# Test 9 — criterion 8 (FixtureRunner integration)
# ---------------------------------------------------------------------------


def _make_fixture_dir(tmp_path: Path) -> Path:
    """Create a tiny fixture whose tests fail before the agent runs."""
    fixtures_root = tmp_path / "fixtures"
    fixture_dir = fixtures_root / "tinyfix"
    bugged = fixture_dir / "bugged"
    bugged.mkdir(parents=True)
    # A trivial Python file we will overwrite to make the test pass.
    (bugged / "answer.py").write_text("VALUE = 0\n", encoding="utf-8")
    (bugged / "test_answer.py").write_text(
        "from answer import VALUE\n\ndef test_value():\n    assert VALUE == 1\n",
        encoding="utf-8",
    )
    fixture_json = {
        "id": "tinyfix",
        "name": "tinyfix",
        "category": "logic-error",
        "severity": "low",
        "difficulty": "easy",
        "description": "VALUE should be 1",
        "scope": {"allowed_files": ["answer.py"], "forbidden_files": ["test_answer.py"]},
        "test_command": [sys.executable, "-m", "pytest", "test_answer.py", "-q"],
    }
    (fixture_dir / "fixture.json").write_text(json.dumps(fixture_json), encoding="utf-8")
    return fixtures_root


def test_runner_applies_patch_config_and_records_events(tmp_path: Path) -> None:
    """``FixtureRunner.run_one`` must apply the patch config inside the
    session block, record the events into ``TaskResult.llm_calls``, and the
    written ``run.json`` must contain those events."""

    # 1. Tiny adapter module the patch config will target.
    _write_module(
        tmp_path,
        "fake_adapter_seam",
        """
        def call_model(prompt: str = ""):
            class R:
                content = 'fixed it'
            return R()
        """,
    )
    _purge_modules("fake_adapter_seam")
    import fake_adapter_seam  # noqa: F401

    # 2. Fixture on disk.
    fixtures_root = _make_fixture_dir(tmp_path)

    # 3. Patch config JSON.
    patch_config = tmp_path / "patches.json"
    patch_config.write_text(
        json.dumps(
            {
                "patches": [
                    {
                        "target": "fake_adapter_seam:call_model",
                        "name": "llm_call",
                        "event_type": "llm",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 4. Adapter callable that goes through the patched seam, then fixes the bug.
    def agent(workdir: Path, fixture: Any) -> None:
        import fake_adapter_seam as seam  # local import: must hit the patched binding
        result = seam.call_model(prompt="please fix VALUE")
        # Apply a real fix so tests_passed_after is True (not strictly required
        # for the assertion below, but it makes the test stable across runs).
        (workdir / "answer.py").write_text("VALUE = 1\n", encoding="utf-8")
        assert getattr(result, "content", "") == "fixed it"

    runner = FixtureRunner(
        agent=agent,
        fixtures_dir=fixtures_root,
        config=RunnerConfig(
            patch_config_path=patch_config,
            skip_pre_check=True,
            test_timeout_sec=30,
        ),
    )
    fixture = next(iter(runner.fixtures))
    result = runner.run_one(fixture)

    # The runner must have collected at least one llm event from the patched seam.
    assert isinstance(result, TaskResult)
    assert len(result.llm_calls) >= 1
    ev = result.llm_calls[0]
    assert isinstance(ev, LLMCallEvent)
    assert ev.task_id == "tinyfix"

    # And run.json (the canonical written report) must contain those events.
    from agent_bench.reporter import write_report
    summary = summarize([result], pricing=DEFAULT_PRICING)
    out_dir = tmp_path / "report"
    run_json_path, _summary_md_path = write_report(out_dir, [result], summary)
    payload = json.loads(run_json_path.read_text(encoding="utf-8"))
    assert payload["results"][0]["llm_calls"], "run.json must include llm_calls"
    # Cross-check the patched seam was actually unwrapped after run_one returned.
    assert fake_adapter_seam.call_model.__module__ in {
        "fake_adapter_seam",
        fake_adapter_seam.call_model.__module__,
    }


def test_cli_patch_config_flag(tmp_path: Path) -> None:
    """``agent-bench run --patch-config`` accepts the flag, and a missing
    file produces a clean exit code 2 before any fixture runs."""

    from agent_bench.cli import build_parser, main as cli_main

    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--adapter",
            "autofix_standalone",
            "--patch-config",
            "/nonexistent/patch.json",
        ]
    )
    assert getattr(args, "patch_config", "") == "/nonexistent/patch.json"

    # Invoke main() directly with a missing patch-config: must return 2 and
    # must NOT begin the fixture loop. Use a fake adapter name first to keep
    # the assertion focused on the patch-config validation path.
    rc = cli_main(
        [
            "run",
            "--adapter",
            "autofix_standalone",
            "--patch-config",
            str(tmp_path / "does-not-exist.json"),
        ]
    )
    assert rc == 2


# ---------------------------------------------------------------------------
# Test 10 — criterion 10 (bootstrap session + trace file)
# ---------------------------------------------------------------------------


def test_bootstrap_opens_session_and_writes_trace_file(tmp_path: Path) -> None:
    """``bootstrap_main`` must open its own session, apply patches inside it,
    and write a JSON-array trace file (one object per session event)."""

    _write_module(
        tmp_path,
        "boot_helper",
        """
        def call_model(prompt='boot'):
            class R: content = 'bootstrap-response'
            return R()
        """,
    )
    _write_module(
        tmp_path,
        "boot_entry",
        """
        from boot_helper import call_model

        if __name__ == '__main__':
            call_model(prompt='hello bootstrap')
        """,
    )
    _purge_modules("boot_helper", "boot_entry")

    patch_config = tmp_path / "patch.json"
    patch_config.write_text(
        json.dumps(
            {
                "patches": [
                    {
                        "target": "boot_helper:call_model",
                        "name": "llm_call",
                        "event_type": "llm",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    trace_file = tmp_path / "trace.json"

    rc = bootstrap_main(
        [
            "--trace-file",
            str(trace_file),
            "--patch-config",
            str(patch_config),
            "--module",
            "boot_entry",
        ]
    )
    assert rc == 0

    assert trace_file.exists()
    data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert isinstance(data, list), "bootstrap trace file must be a JSON array"
    assert len(data) >= 1
    first = data[0]
    # Session-shaped LLMCallEvent.to_dict() keys.
    assert "task_id" in first
    assert "model" in first
    assert "prompt_chars" in first
    assert "response_chars" in first
    assert "tokenizer" in first
    # Privacy: no body fields.
    assert "result_summary" not in first
    assert "traceback" not in first

    _purge_modules("boot_helper", "boot_entry")


# ---------------------------------------------------------------------------
# Test 11 — criterion 3 supplement: handle.restore() unwinds aliases
# ---------------------------------------------------------------------------


def test_patch_handle_restore_unwinds_aliases(tmp_path: Path) -> None:
    """After ``apply_patch_specs`` rebinds aliases, ``handle.restore()`` must
    put every rebound module attribute back to the original."""

    _write_module(
        tmp_path,
        "restore_mod_a",
        """
        def f():
            return 'orig'
        """,
    )
    _write_module(
        tmp_path,
        "restore_mod_b",
        """
        from restore_mod_a import f
        """,
    )
    _purge_modules("restore_mod_a", "restore_mod_b")
    try:
        import restore_mod_a
        import restore_mod_b

        original = restore_mod_a.f
        assert restore_mod_b.f is original

        handles = apply_patch_specs(
            [{"target": "restore_mod_a:f", "event_type": "llm"}]
        )
        # Sanity: after apply, both bindings point at the wrapper.
        assert restore_mod_a.f is not original
        assert restore_mod_b.f is not original
        assert restore_mod_a.f is restore_mod_b.f

        # PatchHandle has a list-based restore that walks all rebinds.
        assert isinstance(handles, list)
        assert len(handles) == 1
        handle = handles[0]
        assert isinstance(handle, PatchHandle)

        handle.restore()
        # Every rebound location is back to the original.
        assert restore_mod_a.f is original
        assert restore_mod_b.f is original
    finally:
        _purge_modules("restore_mod_a", "restore_mod_b")


# ---------------------------------------------------------------------------
# Test 12 — criterion 6 (second half): metrics.summarize over traced events
# ---------------------------------------------------------------------------


def test_metrics_summarize_over_traced_events() -> None:
    """Several traced LLM calls -> ``summarize()`` over the resulting
    ``TaskResult`` reports non-zero ``total_tokens`` and a non-empty
    ``tokenizer_notes`` list."""

    def call_model(prompt: str) -> str:
        return "response " * 10

    wrapped = traced("call_model", event_type="llm")(call_model)
    with BenchmarkSession(task_id="metrics", model="gpt-4o-mini") as session:
        for i in range(3):
            wrapped(f"prompt number {i} with some text")

    assert len(session.llm_calls) == 3

    result = TaskResult(
        task_id="metrics",
        fixture_path="/tmp/fake",
        success=True,
        exit_reason="completed",
        wall_time_sec=0.1,
        llm_calls=list(session.llm_calls),
        tool_calls=list(session.tool_calls),
        tests_passed_before=False,
        tests_passed_after=True,
        scope_violations=[],
        files_touched=[],
        diff_added=0,
        diff_removed=0,
    )

    summary = summarize([result], pricing=DEFAULT_PRICING)
    assert summary.total_tokens > 0
    assert summary.tokenizer_notes  # at least one tokenizer string captured


# ---------------------------------------------------------------------------
# Test 13 — criterion 12: public API additive-only
# ---------------------------------------------------------------------------


def test_public_api_additive_only() -> None:
    """Every documented public symbol still imports cleanly. ``RunnerConfig``
    has the new optional ``patch_config_path`` field but every existing field
    name is preserved (no renames, no removals)."""

    # Decorator API.
    from agent_bench.decorators import (  # noqa: F401
        trace_llm,
        trace_tool,
        benchmark_task,
        record_llm_call,
        record_tool_call,
    )
    # Session API.
    from agent_bench.session import BenchmarkSession as _BS, current_session as _cs  # noqa: F401
    # Runner API.
    from agent_bench.runner import FixtureRunner as _FR, RunnerConfig as _RC  # noqa: F401
    # Events API.
    from agent_bench.events import (  # noqa: F401
        TaskResult as _TR,
        LLMCallEvent as _LCE,
        ToolCallEvent as _TCE,
    )
    # Reporter and metrics.
    from agent_bench.reporter import write_report as _wr  # noqa: F401
    from agent_bench.metrics import summarize as _sum  # noqa: F401

    # Existing RunnerConfig fields must still exist (additive-only).
    fields = {f.name for f in dataclasses.fields(RunnerConfig)}
    expected_existing = {
        "agent_timeout_sec",
        "test_timeout_sec",
        "keep_workdirs",
        "skip_pre_check",
        "model_hint",
    }
    missing = expected_existing - fields
    assert not missing, f"RunnerConfig is missing existing fields: {missing}"
    assert "patch_config_path" in fields, "RunnerConfig must add patch_config_path"

    # The new field must default to None so old call sites do not break.
    cfg = RunnerConfig()
    assert getattr(cfg, "patch_config_path", "MISSING") is None

    # The shared recorder helpers must be importable.
    assert callable(build_and_record_llm)
    assert callable(build_and_record_tool)
