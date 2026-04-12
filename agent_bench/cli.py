"""Command-line interface for the benchmark.

Usage::

    python -m agent_bench list
    python -m agent_bench run --adapter example_adapter --model claude-haiku
    python -m agent_bench report reports/run-2026-04-10/run.json

``--adapter`` picks one of the builtin adapters under ``agent_bench.adapters``
which know how to (a) install the tracer and (b) produce an ``AgentCallable``
bound to a given model + max_steps. For brand-new codebases you can skip
``--adapter`` and import ``FixtureRunner`` directly from Python code, or
describe the seams in a JSON config and pass it via ``--patch-config``.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

from agent_bench.fixture import load_fixtures
from agent_bench.instrumentation._runpy import run_target
from agent_bench.metrics import DEFAULT_PRICING, summarize
from agent_bench.reporter import write_report
from agent_bench.runner import FixtureRunner, RunnerConfig


_DEFAULT_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "python_small"
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_bundle(name_or_path: str) -> list[str]:
    """Load a task bundle JSON and return the task ID list.

    Resolves *name_or_path* as a direct file path first; if that doesn't
    exist, tries ``tasks/<name_or_path>.json`` under the repo root.
    Raises ``SystemExit(2)`` on missing file, invalid JSON, or missing
    ``tasks`` key.
    """
    path = Path(name_or_path)
    if not path.is_file():
        path = _REPO_ROOT / "tasks" / f"{name_or_path}.json"
    if not path.is_file():
        print(f"error: bundle not found: {name_or_path}", file=sys.stderr)
        raise SystemExit(2)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"error: cannot read bundle {path}: {exc}", file=sys.stderr)
        raise SystemExit(2)
    if not isinstance(data, dict) or "tasks" not in data:
        print(f"error: bundle {path} missing 'tasks' key", file=sys.stderr)
        raise SystemExit(2)
    return list(data["tasks"])


def _resolve_bundle_filter(bundle_tasks: list[str], only_csv: str) -> list[str]:
    """Intersect *bundle_tasks* with a comma-separated ``--only`` string.

    When *only_csv* is empty, all bundle tasks are returned unchanged.
    Order is preserved from *bundle_tasks*.
    """
    if not only_csv:
        return list(bundle_tasks)
    only_set = {s.strip() for s in only_csv.split(",") if s.strip()}
    return [t for t in bundle_tasks if t in only_set]


def _is_file_path(adapter_str: str) -> bool:
    """Return True if *adapter_str* looks like a filesystem path."""
    # Strip trailing :attr before checking path characteristics.
    path_part = adapter_str.rsplit(":", 1)[0] if ":" in adapter_str else adapter_str
    return "/" in path_part or "\\" in path_part or path_part.endswith(".py")


def _resolve_adapter(adapter_str: str) -> tuple[ModuleType, str]:
    """Resolve an adapter string into ``(module, callable_attr_name)``.

    Three strategies, tried in order:

    1. **File path** -- contains ``/``, ``\\``, or ends with ``.py``.
       Split on the last ``:`` for an optional attribute name (default
       ``build_agent``).  Relative paths resolve against ``os.getcwd()``.
    2. **Colon syntax** -- contains ``:`` (and is not a file path).
       Split on the last colon into ``(module_path, attr_name)``.
    3. **Short name / dotted module** -- try ``importlib.import_module``
       directly; on ``ModuleNotFoundError`` retry with the
       ``agent_bench.adapters.`` prefix.  Attribute defaults to
       ``build_agent``.

    Raises ``SystemExit(2)`` on failure (module not found, file missing,
    attribute missing).
    """

    # ------------------------------------------------------------------
    # Strategy 1: file path
    # ------------------------------------------------------------------
    if _is_file_path(adapter_str):
        if ":" in adapter_str:
            path_str, attr_name = adapter_str.rsplit(":", 1)
        else:
            path_str, attr_name = adapter_str, "build_agent"

        resolved = Path(path_str)
        if not resolved.is_absolute():
            resolved = Path(os.getcwd()) / resolved
        resolved = resolved.resolve()

        if not resolved.is_file():
            print(
                f"error: adapter file not found: {resolved}",
                file=sys.stderr,
            )
            raise SystemExit(2)

        spec = importlib.util.spec_from_file_location("_adapter_file", str(resolved))
        if spec is None or spec.loader is None:
            print(
                f"error: cannot load adapter from {resolved}",
                file=sys.stderr,
            )
            raise SystemExit(2)

        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:
            print(
                f"error: failed to execute adapter file {resolved}: {exc}",
                file=sys.stderr,
            )
            raise SystemExit(2)

        if not hasattr(mod, attr_name):
            print(
                f"error: adapter module {resolved} has no attribute {attr_name!r}",
                file=sys.stderr,
            )
            raise SystemExit(2)

        return mod, attr_name

    # ------------------------------------------------------------------
    # Strategy 2: colon syntax  (module_path:attr_name)
    # ------------------------------------------------------------------
    if ":" in adapter_str:
        module_path, attr_name = adapter_str.rsplit(":", 1)
        try:
            mod = importlib.import_module(module_path)
        except ModuleNotFoundError as exc:
            print(
                f"error: adapter module {module_path!r} not found ({exc})",
                file=sys.stderr,
            )
            raise SystemExit(2)

        if not hasattr(mod, attr_name):
            print(
                f"error: module {module_path!r} has no attribute {attr_name!r}",
                file=sys.stderr,
            )
            raise SystemExit(2)

        return mod, attr_name

    # ------------------------------------------------------------------
    # Strategy 3: short name or dotted module (default attr = build_agent)
    # ------------------------------------------------------------------
    attr_name = "build_agent"
    try:
        mod = importlib.import_module(adapter_str)
        return mod, attr_name
    except ModuleNotFoundError:
        pass

    prefixed = f"agent_bench.adapters.{adapter_str}"
    try:
        mod = importlib.import_module(prefixed)
        return mod, attr_name
    except ModuleNotFoundError as exc:
        print(
            f"error: adapter {adapter_str!r} not found ({exc})",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _cmd_list(args: argparse.Namespace) -> int:
    fixtures = load_fixtures(Path(args.fixtures))
    if not fixtures.fixtures:
        print("no fixtures found", file=sys.stderr)
        return 1
    for f in fixtures:
        print(f"{f.id:<28} {f.category:<16} {f.severity:<8} {f.difficulty:<8} {f.name}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    # Support run-python subcommand: --agent maps to --adapter.
    adapter_str = getattr(args, "adapter", "") or getattr(args, "agent", "") or ""
    if not adapter_str:
        print(
            "error: --adapter is required for CLI runs.\n"
            "       For a custom agent, import FixtureRunner and pass your own AgentCallable.",
            file=sys.stderr,
        )
        return 2

    # Use the new multi-strategy resolver.
    adapter, attr_name = _resolve_adapter(adapter_str)

    if args.timeout < 0:
        print("error: --timeout must be >= 0 (use 0 for unlimited)", file=sys.stderr)
        return 2

    if args.module and args.script:
        print("error: --module and --script are mutually exclusive", file=sys.stderr)
        return 2

    if not (args.module or args.script) and not hasattr(adapter, attr_name):
        print(f"error: adapter {adapter_str!r} has no {attr_name}()", file=sys.stderr)
        return 2

    if hasattr(adapter, "install"):
        adapter.install()

    if adapter_str == "example_adapter" and not args.patch_config:
        print(
            "warning: --adapter example_adapter has a no-op install() and no "
            "--patch-config; the run will likely capture zero events",
            file=sys.stderr,
        )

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

    # install() has already been called above. Build the AgentCallable:
    # either a runpy-based closure (if --module/--script was set) or the
    # adapter's own build_agent() return value.
    if args.module or args.script:
        stripped_target_args = list(args.target_args or [])
        if stripped_target_args and stripped_target_args[0] == "--":
            stripped_target_args = stripped_target_args[1:]

        def runpy_agent(workdir: Path, fixture) -> None:
            prior_cwd = os.getcwd()
            try:
                os.chdir(workdir)
                try:
                    run_target(
                        module=args.module or None,
                        script=args.script or None,
                        target_argv=list(stripped_target_args),
                    )
                except SystemExit:
                    # Target exited cleanly; treat as successful completion and
                    # let the runner observe whatever events were captured.
                    pass
            finally:
                os.chdir(prior_cwd)

        agent = runpy_agent
    else:
        builder = getattr(adapter, attr_name)
        agent = builder(
            model=args.model or None,
            max_steps=args.max_steps,
            timeout=args.timeout,
        )

    # Resolve --bundle + --only into the effective task filter.
    fixtures_dir = Path(args.fixtures)
    if args.bundle:
        bundle_tasks = _load_bundle(args.bundle)
        only = _resolve_bundle_filter(bundle_tasks, args.only) or None
        # Override fixtures_dir from bundle if user didn't explicitly set --fixtures.
        bundle_path = Path(args.bundle)
        if not bundle_path.is_file():
            bundle_path = _REPO_ROOT / "tasks" / f"{args.bundle}.json"
        if bundle_path.is_file():
            bundle_data = json.loads(bundle_path.read_text(encoding="utf-8"))
            bundle_fixtures_dir = bundle_data.get("fixtures_dir")
            if bundle_fixtures_dir:
                user_explicit = args.fixtures != str(_DEFAULT_FIXTURES)
                if user_explicit:
                    print(
                        f"warning: --fixtures {args.fixtures} overrides bundle's "
                        f"fixtures_dir '{bundle_fixtures_dir}'",
                        file=sys.stderr,
                    )
                else:
                    fixtures_dir = _REPO_ROOT / bundle_fixtures_dir
    else:
        only = [s for s in (args.only or "").split(",") if s.strip()] or None

    # Resolve --fixture-loader if provided.
    fixture_loader_fn = None
    if getattr(args, "fixture_loader", ""):
        loader_str = args.fixture_loader
        try:
            if ":" in loader_str:
                mod_path, fn_name = loader_str.rsplit(":", 1)
            else:
                mod_path, fn_name = loader_str, "load_fixtures"
            loader_mod = importlib.import_module(mod_path)
            fixture_loader_fn = getattr(loader_mod, fn_name)
        except (ModuleNotFoundError, AttributeError) as exc:
            print(f"error: cannot resolve fixture loader {loader_str!r}: {exc}", file=sys.stderr)
            return 2

    using_subprocess = bool(args.module or args.script)
    runner = FixtureRunner(
        agent=agent,
        fixtures_dir=fixtures_dir,
        config=RunnerConfig(
            agent_timeout_sec=args.timeout,
            test_timeout_sec=args.test_timeout,
            keep_workdirs=args.keep_workdirs,
            model_hint=args.model or "",
            patch_config_path=patch_config_path,
            subprocess_mode=using_subprocess,
            subprocess_module=args.module or None,
            subprocess_script=args.script or None,
            fixture_loader=fixture_loader_fn,
        ),
    )

    results = runner.run_all(only=only)
    summary = summarize(results, pricing=DEFAULT_PRICING)

    out_dir = Path(args.output) if args.output else _auto_output_dir(adapter_str)
    run_json, summary_md = write_report(
        out_dir,
        results,
        summary,
        config={
            "adapter": adapter_str,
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
    p_run.add_argument(
        "--bundle",
        default="",
        help="Task bundle name (e.g. 'quick') or path to a bundle JSON file",
    )
    p_run.add_argument("--model", default="")
    p_run.add_argument("--max-steps", type=int, default=12)
    p_run.add_argument(
        "--timeout",
        type=int,
        default=300,
        help=(
            "Max wall-clock seconds for the agent per fixture. "
            "0 = unlimited (no enforcement). "
            "With --module/--script: enforced via subprocess kill. "
            "Without --module/--script: enforced via thread abandonment "
            "(the runaway agent may keep running in the background; "
            "its result is discarded)."
        ),
    )
    p_run.add_argument("--test-timeout", type=int, default=120)
    p_run.add_argument("--keep-workdirs", action="store_true")
    p_run.add_argument(
        "--patch-config",
        default="",
        help="JSON patch config for runtime instrumentation (applied during the session)",
    )
    p_run.add_argument("--module", default="", help="Python module to run via runpy (e.g. my_agent)")
    p_run.add_argument("--script", default="", help="Python script path to run via runpy")
    p_run.add_argument(
        "--fixture-loader",
        default="",
        help="module:callable that loads custom fixtures (e.g. mypkg.loaders:load)",
    )
    p_run.add_argument(
        "target_args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Arguments forwarded to the target module/script (after --)",
    )
    p_run.set_defaults(func=_cmd_run)

    # run-python: alias for run with --agent instead of --adapter (C19, C20)
    p_run_py = subs.add_parser(
        "run-python",
        help="Run the benchmark against a Python agent (alias for 'run')",
    )
    p_run_py.add_argument("--agent", default="", help="Adapter spec (same syntax as --adapter)")
    p_run_py.add_argument("--fixtures", default=str(_DEFAULT_FIXTURES))
    p_run_py.add_argument("--output", default="")
    p_run_py.add_argument("--only", default="", help="comma-separated fixture ids")
    p_run_py.add_argument(
        "--bundle",
        default="",
        help="Task bundle name (e.g. 'quick') or path to a bundle JSON file",
    )
    p_run_py.add_argument("--model", default="")
    p_run_py.add_argument("--max-steps", type=int, default=12)
    p_run_py.add_argument("--timeout", type=int, default=300)
    p_run_py.add_argument("--test-timeout", type=int, default=120)
    p_run_py.add_argument("--keep-workdirs", action="store_true")
    p_run_py.add_argument("--patch-config", default="")
    p_run_py.add_argument("--module", default="")
    p_run_py.add_argument("--script", default="")
    p_run_py.add_argument(
        "--fixture-loader",
        default="",
        help="module:callable that loads custom fixtures (e.g. mypkg.loaders:load)",
    )
    p_run_py.add_argument(
        "target_args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Arguments forwarded to the target module/script (after --)",
    )
    p_run_py.set_defaults(func=_cmd_run)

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
