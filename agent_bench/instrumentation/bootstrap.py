"""Run a module or script under runtime-applied trace patches."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from agent_bench.instrumentation.core import apply_patch_specs, load_patch_specs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-file", required=True, help="JSONL file that will receive trace events")
    parser.add_argument("--patch-config", required=True, help="JSON patch config with module:attr targets")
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
    handles = apply_patch_specs(specs, trace_file=Path(args.trace_file))
    original_argv = sys.argv[:]
    try:
        if args.module:
            sys.argv = [args.module, *extra_args]
            runpy.run_module(args.module, run_name="__main__")
        else:
            script_path = str(Path(args.script).resolve())
            sys.argv = [script_path, *extra_args]
            runpy.run_path(script_path, run_name="__main__")
    finally:
        sys.argv = original_argv
        for handle in reversed(handles):
            handle.restore()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
