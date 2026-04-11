"""Command-line interface for the benchmark.

Usage::

    python -m agent_bench list
    python -m agent_bench run --adapter autofix_standalone
    python -m agent_bench run --adapter autofix_standalone \
        --fixtures fixtures/python_small \
        --output reports/run-2026-04-10 \
        --only off_by_one,missing_return \
        --model claude-haiku \
        --max-steps 12
    python -m agent_bench report reports/run-2026-04-10/run.json

``--adapter`` picks one of the builtin adapters under ``agent_bench.adapters``
which know how to (a) install the tracer and (b) produce an ``AgentCallable``
bound to a given model + max_steps. For brand-new codebases you can skip
``--adapter`` and import ``FixtureRunner`` directly from Python code.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from agent_bench.fixture import load_fixtures
from agent_bench.metrics import DEFAULT_PRICING, summarize
from agent_bench.reporter import write_report
from agent_bench.runner import FixtureRunner, RunnerConfig


_DEFAULT_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "python_small"


def _cmd_list(args: argparse.Namespace) -> int:
    fixtures = load_fixtures(Path(args.fixtures))
    if not fixtures.fixtures:
        print("no fixtures found", file=sys.stderr)
        return 1
    for f in fixtures:
        print(f"{f.id:<28} {f.category:<16} {f.severity:<8} {f.difficulty:<8} {f.name}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if not args.adapter:
        print(
            "error: --adapter is required for CLI runs.\n"
            "       For a custom agent, import FixtureRunner and pass your own AgentCallable.",
            file=sys.stderr,
        )
        return 2

    adapter_mod_name = f"agent_bench.adapters.{args.adapter}"
    try:
        adapter = importlib.import_module(adapter_mod_name)
    except ModuleNotFoundError as exc:
        print(f"error: adapter {args.adapter!r} not found ({exc})", file=sys.stderr)
        return 2

    if not hasattr(adapter, "build_agent"):
        print(f"error: adapter {args.adapter!r} has no build_agent()", file=sys.stderr)
        return 2

    patch_config_path = None
    if args.patch_config:
        patch_config_path = Path(args.patch_config)
        if not patch_config_path.exists():
            print(
                f"error: --patch-config file not found: {patch_config_path}",
                file=sys.stderr,
            )
            return 2
        if not patch_config_path.is_file():
            print(
                f"error: --patch-config path is not a regular file: {patch_config_path}",
                file=sys.stderr,
            )
            return 2

    # The adapter installs its tracer hooks at import time. It then returns
    # an AgentCallable shaped (workdir, fixture) -> None.
    agent = adapter.build_agent(
        model=args.model or None,
        max_steps=args.max_steps,
        timeout=args.timeout,
    )

    runner = FixtureRunner(
        agent=agent,
        fixtures_dir=Path(args.fixtures),
        config=RunnerConfig(
            agent_timeout_sec=args.timeout,
            test_timeout_sec=args.test_timeout,
            keep_workdirs=args.keep_workdirs,
            model_hint=args.model or "",
            patch_config_path=patch_config_path,
        ),
    )

    only = [s for s in (args.only or "").split(",") if s.strip()] or None
    results = runner.run_all(only=only)
    summary = summarize(results, pricing=DEFAULT_PRICING)

    out_dir = Path(args.output) if args.output else _auto_output_dir(args.adapter)
    run_json, summary_md = write_report(
        out_dir,
        results,
        summary,
        config={
            "adapter": args.adapter,
            "model": args.model,
            "max_steps": args.max_steps,
            "timeout": args.timeout,
            "fixtures": str(args.fixtures),
            "only": args.only or "",
        },
    )

    print(f"\npass rate: {summary.pass_rate*100:.1f}% ({summary.resolved}/{summary.total_tasks})")
    print(f"total tokens: {summary.total_tokens:,}")
    print(f"mean tokens/task: {summary.mean_tokens:,.0f}")
    print(f"report: {run_json}")
    print(f"summary: {summary_md}")
    return 0 if summary.resolved == summary.total_tasks else 1


def _cmd_report(args: argparse.Namespace) -> int:
    path = Path(args.run_json)
    if not path.exists():
        print(f"error: {path} not found", file=sys.stderr)
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    print("\n# agent-bench report\n")
    for k in (
        "total_tasks",
        "resolved",
        "pass_rate",
        "total_tokens",
        "mean_tokens",
        "median_tokens",
        "max_tokens",
        "token_snowball_index",
        "expensive_failure_ratio",
        "token_efficiency_per_1k",
        "resource_auc",
        "scope_discipline",
        "total_cost_usd",
        "cost_per_resolved_task",
    ):
        if k in summary:
            print(f"- {k}: {summary[k]}")
    print()
    print("| task | pass | steps | tokens | $ |")
    print("|------|:----:|-----:|-------:|--:|")
    for r in payload.get("results", []):
        mark = "✅" if r.get("success") else "❌"
        print(
            f"| {r.get('task_id'):<20} | {mark} | {r.get('steps')} | "
            f"{r.get('total_tokens'):,} | ${r.get('estimated_cost_usd', 0):.4f} |"
        )
    return 0


def _auto_output_dir(adapter: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("reports") / f"{adapter}-{stamp}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-bench")
    subs = parser.add_subparsers(dest="command", required=True)

    p_list = subs.add_parser("list", help="List available fixtures")
    p_list.add_argument("--fixtures", default=str(_DEFAULT_FIXTURES))
    p_list.set_defaults(func=_cmd_list)

    p_run = subs.add_parser("run", help="Run the benchmark against an adapter")
    p_run.add_argument("--adapter", default="", help="Adapter module name under agent_bench.adapters")
    p_run.add_argument("--fixtures", default=str(_DEFAULT_FIXTURES))
    p_run.add_argument("--output", default="")
    p_run.add_argument("--only", default="", help="comma-separated fixture ids")
    p_run.add_argument("--model", default="")
    p_run.add_argument("--max-steps", type=int, default=12)
    p_run.add_argument("--timeout", type=int, default=300)
    p_run.add_argument("--test-timeout", type=int, default=120)
    p_run.add_argument("--keep-workdirs", action="store_true")
    p_run.add_argument(
        "--patch-config",
        default="",
        help="JSON patch config for runtime instrumentation (applied during the session)",
    )
    p_run.set_defaults(func=_cmd_run)

    p_report = subs.add_parser("report", help="Re-render a run.json")
    p_report.add_argument("run_json")
    p_report.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
