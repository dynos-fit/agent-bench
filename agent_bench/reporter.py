"""Emit run reports.

Two artifacts per run:

  - ``run.json`` — full fidelity. Every LLM call, every tool call, every
    fixture, plus the aggregate summary. Machine-readable source of truth.
  - ``summary.md`` — human-readable top sheet with one row per fixture and
    the aggregate block.

The markdown is deliberately minimal — no charts, no external deps — so it
renders in any Git host and can be diffed between runs.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_bench.events import TaskResult
from agent_bench.metrics import RunSummary, estimate_cost, DEFAULT_PRICING


def write_report(
    output_dir: Path,
    results: list[TaskResult],
    summary: RunSummary,
    *,
    config: dict[str, Any] | None = None,
    pricing: dict[str, tuple[float, float]] | None = None,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pricing = pricing or DEFAULT_PRICING
    per_task_costs = {r.task_id: estimate_cost(r, pricing) for r in results}

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": dict(config or {}),
        "summary": summary.to_dict(),
        "pricing_used": {k: list(v) for k, v in pricing.items()},
        "results": [
            {**r.to_dict(), "estimated_cost_usd": per_task_costs[r.task_id]}
            for r in results
        ],
    }

    run_json = output_dir / "run.json"
    run_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_md = output_dir / "summary.md"
    summary_md.write_text(_render_markdown(results, summary, per_task_costs, config), encoding="utf-8")

    return run_json, summary_md


def _render_markdown(
    results: list[TaskResult],
    summary: RunSummary,
    costs: dict[str, float],
    config: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    lines.append("# agent-bench run")
    lines.append("")
    lines.append(f"_generated {datetime.now(timezone.utc).isoformat()}_")
    lines.append("")
    if config:
        lines.append("## Config")
        lines.append("")
        for k, v in sorted(config.items()):
            lines.append(f"- **{k}**: `{v}`")
        lines.append("")

    lines.append("## Aggregate")
    lines.append("")
    lines.append(f"- Pass rate: **{summary.pass_rate*100:.1f}%** ({summary.resolved}/{summary.total_tasks})")
    lines.append(f"- Total tokens: {summary.total_tokens:,} (in: {summary.total_input_tokens:,}, out: {summary.total_output_tokens:,})")
    lines.append(f"- Mean tokens/task: {summary.mean_tokens:,.0f}")
    lines.append(f"- Median tokens/task: {summary.median_tokens:,.0f}")
    lines.append(f"- Max tokens/task: {summary.max_tokens:,}")
    lines.append(f"- Token snowball index (max/median): {summary.token_snowball_index:.2f}")
    lines.append(f"- Expensive failure ratio (fail_avg / success_avg): {summary.expensive_failure_ratio:.2f}")
    lines.append(f"- Token efficiency (resolved per 1k tokens): {summary.token_efficiency_per_1k:.3f}")
    lines.append(f"- Resource AUC (higher is better): {summary.resource_auc:.3f}")
    lines.append(f"- Scope discipline: {summary.scope_discipline*100:.1f}%")
    lines.append(f"- Mean steps/task: {summary.mean_steps:.1f}")
    lines.append(f"- Mean wall time/task: {summary.mean_wall_time_sec:.1f}s")
    lines.append(f"- Estimated total cost: ${summary.total_cost_usd:.4f}")
    lines.append(f"- Cost per resolved task: ${summary.cost_per_resolved_task:.4f}")
    if summary.tool_call_totals:
        parts = ", ".join(f"{k}={v}" for k, v in sorted(summary.tool_call_totals.items()))
        lines.append(f"- Tool calls: {parts}")
    if summary.tokenizer_notes:
        lines.append(f"- Tokenizers: {', '.join(summary.tokenizer_notes)}")
    lines.append("")

    lines.append("## Per task")
    lines.append("")
    lines.append("| task | pass | steps | tokens (in/out) | tools | scope | wall | $ |")
    lines.append("|------|:----:|-----:|----------------:|:------|:------|-----:|--:|")
    for r in results:
        pass_mark = "✅" if r.success else "❌"
        tokens = f"{r.total_input_tokens:,}/{r.total_output_tokens:,}"
        tools = ",".join(f"{k}:{v}" for k, v in sorted(r.tool_call_counts.items())) or "-"
        scope = "clean" if not r.scope_violations else f"{len(r.scope_violations)} viol"
        wall = f"{r.wall_time_sec:.1f}s"
        cost = f"${costs.get(r.task_id, 0.0):.4f}"
        lines.append(
            f"| {r.task_id} | {pass_mark} | {r.steps} | {tokens} | {tools} | {scope} | {wall} | {cost} |"
        )
    lines.append("")

    failed = [r for r in results if not r.success]
    if failed:
        lines.append("## Failures")
        lines.append("")
        for r in failed:
            lines.append(f"### {r.task_id} — {r.exit_reason}")
            if r.scope_violations:
                lines.append(f"- scope: {', '.join(r.scope_violations)}")
            if r.agent_error:
                lines.append(f"- agent error: `{r.agent_error.splitlines()[0]}`")
            tail = r.extra.get("post_test_stdout_tail") if isinstance(r.extra, dict) else None
            if tail:
                lines.append("")
                lines.append("```")
                lines.append(str(tail))
                lines.append("```")
            lines.append("")

    return "\n".join(lines) + "\n"
