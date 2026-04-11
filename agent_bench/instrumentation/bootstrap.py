"""Run a module or script under runtime-applied trace patches inside a BenchmarkSession."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

from agent_bench.instrumentation.core import apply_patch_specs, load_patch_specs
from agent_bench.session import BenchmarkSession


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trace-file",
        default="",
        help="Optional JSON array of session events (LLMCallEvent + ToolCallEvent) to write after the run.",
    )
    parser.add_argument(
        "--patch-config",
        required=True,
        help="JSON patch config with module:attr targets",
    )
    parser.add_argument(
        "--task-id",
        default="bootstrap",
        help="Task ID used for the BenchmarkSession (default: bootstrap)",
    )
    parser.add_argument("--module", default="", help="Module to run, e.g. my_agent.cli")
    parser.add_argument("--script", default="", help="Script path to run")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments for the target")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if bool(args.module) == bool(args.script):
        parser.error("exactly one of --module or --script is required")

    extra_args = list(args.args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    specs = load_patch_specs(Path(args.patch_config))

    session = BenchmarkSession(task_id=args.task_id)
    exit_code = 0
    run_exc: BaseException | None = None

    original_argv = sys.argv[:]
    try:
        with session:
            patch_handles = apply_patch_specs(specs)
            try:
                try:
                    if args.module:
                        sys.argv = [args.module, *extra_args]
                        runpy.run_module(args.module, run_name="__main__")
                    else:
                        script_path = str(Path(args.script).resolve())
                        sys.argv = [script_path, *extra_args]
                        runpy.run_path(script_path, run_name="__main__")
                except SystemExit as exc:
                    # Normal exit from target — honor its code but don't crash.
                    exit_code = int(exc.code) if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                except BaseException as exc:
                    # Capture and re-raise after handles restore.
                    run_exc = exc
                    exit_code = 1
            finally:
                for handle in reversed(patch_handles):
                    try:
                        handle.restore()
                    except Exception:
                        pass
    finally:
        sys.argv = original_argv

    # Write trace file AFTER the session has exited so events are frozen.
    if args.trace_file:
        trace_path = Path(args.trace_file)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        events = [e.to_dict() for e in session.llm_calls] + [e.to_dict() for e in session.tool_calls]
        trace_path.write_text(json.dumps(events, indent=2), encoding="utf-8")

    if run_exc is not None:
        raise run_exc
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
