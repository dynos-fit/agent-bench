"""FixtureRunner — orchestrates fixture prep, agent invocation, and verification.

The runner knows nothing about any specific agent. It takes a callable of
type ``AgentCallable``:

    def my_agent(workdir: Path, fixture: Fixture) -> None: ...

The agent is free to do whatever it likes inside ``workdir``. Because the
LLM and tool-dispatch seams are decorated (or instrumented via an adapter),
every LLM call and tool call that happens during that invocation is captured
by the currently-active ``BenchmarkSession`` — which the runner manages.

The runner:
  1. Copies fixture.bugged_dir to a temp workdir.
  2. Runs tests once to confirm they fail (sanity-checks the fixture itself).
  3. Opens a BenchmarkSession.
  4. Calls ``agent(workdir, fixture)``.
  5. Closes the session.
  6. Runs tests again.
  7. Computes scope + diff.
  8. Returns a TaskResult.

It never touches the fixture source tree.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from agent_bench.events import LLMCallEvent, TaskResult, ToolCallEvent
from agent_bench.fixture import Fixture, FixtureSet, load_fixtures
from agent_bench.session import BenchmarkSession
from agent_bench.verifier import compute_scope_result, run_tests, run_verification_steps


AgentCallable = Callable[[Path, Fixture], None]


@dataclass
class RunnerConfig:
    agent_timeout_sec: int = 300
    test_timeout_sec: int = 120
    keep_workdirs: bool = False
    skip_pre_check: bool = False
    model_hint: str = ""
    patch_config_path: Path | None = None
    subprocess_mode: bool = False
    subprocess_module: str | None = None
    subprocess_script: str | None = None
    fixture_loader: Callable[[Path], FixtureSet] | None = None


class FixtureRunner:
    def __init__(
        self,
        *,
        agent: AgentCallable | None = None,
        fixtures_dir: Path | str,
        config: RunnerConfig | None = None,
    ) -> None:
        resolved_config = config or RunnerConfig()
        if agent is None and not resolved_config.subprocess_mode:
            raise TypeError("agent is required when subprocess_mode is False")
        self.agent = agent
        self.fixtures_dir = Path(fixtures_dir)
        self.config = resolved_config
        if self.config.fixture_loader is not None:
            self._fixtures: FixtureSet = self.config.fixture_loader(self.fixtures_dir)
        else:
            self._fixtures = load_fixtures(self.fixtures_dir)

    @property
    def fixtures(self) -> FixtureSet:
        return self._fixtures

    def run_all(self, *, only: Iterable[str] | None = None) -> list[TaskResult]:
        selected = self._fixtures.filter(list(only) if only else None)
        results: list[TaskResult] = []
        for fixture in selected:
            results.append(self.run_one(fixture))
        return results

    def run_one(self, fixture: Fixture) -> TaskResult:
        workdir = Path(tempfile.mkdtemp(prefix=f"afbench_{fixture.id}_"))
        try:
            shutil.copytree(fixture.bugged_dir, workdir, dirs_exist_ok=True)
            baseline = Path(tempfile.mkdtemp(prefix=f"afbench_base_{fixture.id}_"))
            shutil.copytree(fixture.bugged_dir, baseline, dirs_exist_ok=True)

            # 1. Sanity: tests should fail here; otherwise the fixture is broken.
            if self.config.skip_pre_check:
                pre = None
                tests_passed_before = False
            else:
                pre = run_tests(workdir, fixture.test_command, timeout=self.config.test_timeout_sec)
                tests_passed_before = pre.passed
                if pre.passed:
                    return self._fail(
                        fixture,
                        workdir,
                        baseline,
                        reason="fixture_broken:tests_already_pass",
                        tests_passed_before=True,
                        tests_passed_after=True,
                        agent_error="",
                    )

            # 2. Invoke the agent under a BenchmarkSession.
            agent_error = ""
            exit_reason = "completed"
            started = time.monotonic()
            stdout_bytes = b""
            stderr_bytes = b""

            if self.config.subprocess_mode:
                # --- Subprocess dispatch path ---
                session = BenchmarkSession(task_id=fixture.id, model=self.config.model_hint)
                trace_file = workdir.parent / f"trace_{fixture.id}.json"
                argv = [
                    sys.executable, "-m", "agent_bench.instrumentation.bootstrap",
                    "--task-id", fixture.id,
                    "--trace-file", str(trace_file),
                ]
                if self.config.patch_config_path is not None:
                    argv += ["--patch-config", str(self.config.patch_config_path)]
                if self.config.subprocess_module:
                    argv += ["--module", self.config.subprocess_module]
                elif self.config.subprocess_script:
                    argv += ["--script", self.config.subprocess_script]

                timeout = self.config.agent_timeout_sec or None
                child_env = os.environ.copy()
                # Ensure the child process can import agent_bench and other
                # packages available to the parent interpreter.
                child_env["PYTHONPATH"] = os.pathsep.join(sys.path)
                proc = subprocess.Popen(
                    argv, cwd=workdir, env=child_env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                timed_out = False
                try:
                    stdout_bytes, stderr_bytes = proc.communicate(timeout=timeout)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    stdout_bytes, stderr_bytes = proc.communicate()
                    timed_out = True

                elapsed = time.monotonic() - started

                if timed_out:
                    exit_reason = "timed_out"
                    agent_error = f"agent exceeded {self.config.agent_timeout_sec}s budget"
                elif proc.returncode != 0:
                    exit_reason = "agent_exception"
                    agent_error = (
                        f"subprocess exited with code {proc.returncode}\n"
                        f"{stderr_bytes.decode(errors='replace')[-500:]}"
                    )

                # Read trace file defensively
                try:
                    trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
                    if not isinstance(trace_data, list):
                        trace_data = []
                except (FileNotFoundError, json.JSONDecodeError, OSError):
                    trace_data = []

                # Reconstruct events from trace data
                for ev in trace_data:
                    if not isinstance(ev, dict):
                        continue
                    if ev.get("type") == "tool_call":
                        ev_copy = {k: v for k, v in ev.items() if k != "type"}
                        try:
                            session.tool_calls.append(ToolCallEvent(**ev_copy))
                        except TypeError:
                            pass
                    else:
                        ev_copy = {k: v for k, v in ev.items() if k != "type"}
                        try:
                            session.llm_calls.append(LLMCallEvent(**ev_copy))
                        except TypeError:
                            pass

            else:
                # --- Thread+join dispatch path ---
                session = BenchmarkSession(task_id=fixture.id, model=self.config.model_hint)
                try:
                    with session:
                        patch_handles: list[Any] = []
                        try:
                            if self.config.patch_config_path is not None:
                                from agent_bench.instrumentation.core import (
                                    apply_patch_specs,
                                    load_patch_specs,
                                )
                                specs = load_patch_specs(self.config.patch_config_path)
                                patch_handles = apply_patch_specs(specs)

                            result_box: dict[str, Any] = {}

                            def _runner() -> None:
                                # Propagate session to child thread's
                                # thread-local stack so tracer decorators
                                # record events into the shared session.
                                from agent_bench.session import _stack
                                _stack().append(session)
                                try:
                                    self.agent(workdir, fixture)  # type: ignore[misc]
                                except BaseException as exc:
                                    result_box["exc"] = exc
                                finally:
                                    stack = _stack()
                                    if stack and stack[-1] is session:
                                        stack.pop()

                            thread = threading.Thread(target=_runner, daemon=True)
                            thread.start()
                            timeout = self.config.agent_timeout_sec or None
                            thread.join(timeout=timeout)

                            if thread.is_alive():
                                exit_reason = "timed_out"
                                agent_error = (
                                    f"agent exceeded {self.config.agent_timeout_sec}s budget "
                                    f"(thread abandoned; may still be running)"
                                )
                            elif "exc" in result_box:
                                raise result_box["exc"]
                        finally:
                            for handle in reversed(patch_handles):
                                try:
                                    handle.restore()
                                except Exception:
                                    pass
                except Exception as exc:
                    if exit_reason != "timed_out":
                        agent_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
                        exit_reason = "agent_exception"

                elapsed = time.monotonic() - started

            # 3. Verify.
            v_steps = fixture.verification_steps
            failure_name = ""
            if v_steps:
                all_passed, failure_name, v_results = run_verification_steps(
                    workdir, v_steps, timeout=self.config.test_timeout_sec,
                )
                # Synthesise a TestOutcome-compatible object for downstream logic.
                post_passed = all_passed
                post_stdout = "\n".join(r.get("stdout", "") for r in v_results)
                post_stderr = "\n".join(r.get("stderr", "") for r in v_results)
            else:
                post_obj = run_tests(workdir, fixture.test_command, timeout=self.config.test_timeout_sec)
                post_passed = post_obj.passed
                post_stdout = post_obj.stdout
                post_stderr = post_obj.stderr
                v_results = []

            scope = compute_scope_result(
                workdir,
                baseline,
                allowed_files=fixture.allowed_files,
                forbidden_files=fixture.forbidden_files,
            )

            success = post_passed and not scope.violations and not agent_error
            if not success and exit_reason == "completed":
                if scope.violations:
                    exit_reason = "scope_violation"
                elif not post_passed:
                    exit_reason = "tests_failed"

            extra: dict[str, Any] = {
                "category": fixture.category,
                "severity": fixture.severity,
                "difficulty": fixture.difficulty,
                "post_test_stdout_tail": post_stdout[-500:],
                "post_test_stderr_tail": post_stderr[-500:],
            }
            if v_results:
                extra["verification_results"] = v_results
            if not post_passed and failure_name:
                extra["failed_verification_step"] = failure_name
            if self.config.subprocess_mode:
                extra["subprocess_stdout_tail"] = stdout_bytes.decode(errors="replace")[-500:]
                extra["subprocess_stderr_tail"] = stderr_bytes.decode(errors="replace")[-500:]

            return TaskResult(
                task_id=fixture.id,
                fixture_path=str(fixture.root),
                success=success,
                exit_reason=exit_reason,
                wall_time_sec=elapsed,
                llm_calls=list(session.llm_calls),
                tool_calls=list(session.tool_calls),
                tests_passed_before=tests_passed_before,
                tests_passed_after=post_passed,
                scope_violations=scope.violations,
                files_touched=scope.files_touched,
                diff_added=scope.diff_added,
                diff_removed=scope.diff_removed,
                agent_error=agent_error,
                extra=extra,
            )
        finally:
            if not self.config.keep_workdirs:
                shutil.rmtree(workdir, ignore_errors=True)
                try:
                    shutil.rmtree(baseline, ignore_errors=True)  # type: ignore[name-defined]
                except Exception:
                    pass

    def _fail(
        self,
        fixture: Fixture,
        workdir: Path,
        baseline: Path,
        *,
        reason: str,
        tests_passed_before: bool,
        tests_passed_after: bool,
        agent_error: str,
    ) -> TaskResult:
        return TaskResult(
            task_id=fixture.id,
            fixture_path=str(fixture.root),
            success=False,
            exit_reason=reason,
            wall_time_sec=0.0,
            llm_calls=[],
            tool_calls=[],
            tests_passed_before=tests_passed_before,
            tests_passed_after=tests_passed_after,
            scope_violations=[],
            files_touched=[],
            diff_added=0,
            diff_removed=0,
            agent_error=agent_error,
        )
