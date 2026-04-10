"""Aggregate metrics across a run.

The design borrows from SWE-Effi (arxiv 2509.09853):

- **Pass rate** — the ground truth.
- **Token efficiency** — resolved tasks per 1k total tokens.
- **Cost per resolved task** — dollars spent divided by tasks actually fixed.
- **Expensive failure ratio** — mean tokens on failed runs / mean tokens on
  successful runs. A ratio above ~1.5 indicates the "token snowball" pattern
  where the model burns budget while stuck.
- **Token snowball index** — max task tokens / median task tokens. Flags
  runaway outliers.
- **Scope discipline** — fraction of runs with zero scope violations.
- **Resource AUC** — area under the cumulative-resolved-vs-cumulative-tokens
  curve, normalized to [0, 1]. Higher = fewer tokens spent to reach the same
  solve count.

All aggregates are derived from the list of ``TaskResult`` objects. Nothing is
computed live — the runner calls ``summarize(results, pricing)`` after every
task is done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, median
from typing import Any

from agent_bench.events import TaskResult


# Token pricing is model-dependent and moves often. We keep a small default
# table and allow callers to override it per run. Prices are USD per 1M tokens
# (input, output). These are approximations used for relative comparisons.
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "claude-haiku": (0.80, 4.00),
    "claude-sonnet": (3.00, 15.00),
    "claude-opus": (15.00, 75.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5": (5.00, 20.00),
    "default": (1.00, 3.00),
}


def _match_pricing(model: str, pricing: dict[str, tuple[float, float]]) -> tuple[float, float]:
    if not model:
        return pricing.get("default", (0.0, 0.0))
    low = model.lower()
    for key, price in pricing.items():
        if key == "default":
            continue
        if key.lower() in low:
            return price
    return pricing.get("default", (0.0, 0.0))


def estimate_cost(result: TaskResult, pricing: dict[str, tuple[float, float]]) -> float:
    total = 0.0
    for ev in result.llm_calls:
        in_rate, out_rate = _match_pricing(ev.model, pricing)
        total += (ev.input_tokens / 1_000_000) * in_rate
        total += (ev.output_tokens / 1_000_000) * out_rate
    return total


def _resource_auc(results: list[TaskResult]) -> float:
    """Cumulative resolved vs cumulative tokens, normalized to [0, 1].

    We sort tasks by tokens ascending, then walk the curve. A perfect run
    that solves everything with zero tokens would give AUC = 1.0; a run that
    needs the full budget before solving anything gives AUC close to 0.0.
    """
    if not results:
        return 0.0
    ordered = sorted(results, key=lambda r: r.total_tokens)
    total_tokens = sum(r.total_tokens for r in ordered) or 1
    total_resolved = sum(1 for r in ordered if r.success) or 1

    prev_x = 0.0
    prev_y = 0.0
    auc = 0.0
    running_tokens = 0
    running_resolved = 0
    for r in ordered:
        running_tokens += r.total_tokens
        if r.success:
            running_resolved += 1
        x = running_tokens / total_tokens
        y = running_resolved / total_resolved
        auc += (x - prev_x) * (prev_y + y) / 2
        prev_x, prev_y = x, y
    # Higher = better: a curve that reaches y=1 early has area close to 1.
    return max(0.0, min(1.0, auc))


@dataclass
class RunSummary:
    total_tasks: int
    resolved: int
    pass_rate: float
    mean_tokens: float
    median_tokens: float
    max_tokens: int
    token_snowball_index: float
    expensive_failure_ratio: float
    token_efficiency_per_1k: float
    total_tokens: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    cost_per_resolved_task: float
    scope_discipline: float
    mean_steps: float
    mean_wall_time_sec: float
    resource_auc: float
    tool_call_totals: dict[str, int] = field(default_factory=dict)
    tokenizer_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tasks": self.total_tasks,
            "resolved": self.resolved,
            "pass_rate": self.pass_rate,
            "mean_tokens": self.mean_tokens,
            "median_tokens": self.median_tokens,
            "max_tokens": self.max_tokens,
            "token_snowball_index": self.token_snowball_index,
            "expensive_failure_ratio": self.expensive_failure_ratio,
            "token_efficiency_per_1k": self.token_efficiency_per_1k,
            "total_tokens": self.total_tokens,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": self.total_cost_usd,
            "cost_per_resolved_task": self.cost_per_resolved_task,
            "scope_discipline": self.scope_discipline,
            "mean_steps": self.mean_steps,
            "mean_wall_time_sec": self.mean_wall_time_sec,
            "resource_auc": self.resource_auc,
            "tool_call_totals": dict(self.tool_call_totals),
            "tokenizer_notes": list(self.tokenizer_notes),
        }


def summarize(
    results: list[TaskResult],
    *,
    pricing: dict[str, tuple[float, float]] | None = None,
) -> RunSummary:
    pricing = pricing or DEFAULT_PRICING
    if not results:
        return RunSummary(
            total_tasks=0,
            resolved=0,
            pass_rate=0.0,
            mean_tokens=0.0,
            median_tokens=0.0,
            max_tokens=0,
            token_snowball_index=0.0,
            expensive_failure_ratio=0.0,
            token_efficiency_per_1k=0.0,
            total_tokens=0,
            total_input_tokens=0,
            total_output_tokens=0,
            total_cost_usd=0.0,
            cost_per_resolved_task=0.0,
            scope_discipline=1.0,
            mean_steps=0.0,
            mean_wall_time_sec=0.0,
            resource_auc=0.0,
        )

    resolved = [r for r in results if r.success]
    failed = [r for r in results if not r.success]
    token_values = [r.total_tokens for r in results] or [0]
    input_total = sum(r.total_input_tokens for r in results)
    output_total = sum(r.total_output_tokens for r in results)
    total_tokens = input_total + output_total
    med = median(token_values)
    mx = max(token_values)
    snowball = (mx / med) if med else 0.0
    mean_success = mean([r.total_tokens for r in resolved]) if resolved else 0.0
    mean_failure = mean([r.total_tokens for r in failed]) if failed else 0.0
    expensive_ratio = (mean_failure / mean_success) if mean_success else 0.0
    efficiency = (len(resolved) / total_tokens * 1000) if total_tokens else 0.0
    costs = [estimate_cost(r, pricing) for r in results]
    total_cost = sum(costs)
    cost_per_fix = (total_cost / len(resolved)) if resolved else 0.0
    scope_clean = sum(1 for r in results if not r.scope_violations)
    discipline = scope_clean / len(results)
    mean_steps = mean([r.steps for r in results])
    mean_time = mean([r.wall_time_sec for r in results])

    tool_totals: dict[str, int] = {}
    for r in results:
        for k, v in r.tool_call_counts.items():
            tool_totals[k] = tool_totals.get(k, 0) + v

    tokenizers = set()
    for r in results:
        for ev in r.llm_calls:
            tokenizers.add(ev.tokenizer)

    return RunSummary(
        total_tasks=len(results),
        resolved=len(resolved),
        pass_rate=len(resolved) / len(results),
        mean_tokens=mean(token_values),
        median_tokens=med,
        max_tokens=mx,
        token_snowball_index=snowball,
        expensive_failure_ratio=expensive_ratio,
        token_efficiency_per_1k=efficiency,
        total_tokens=total_tokens,
        total_input_tokens=input_total,
        total_output_tokens=output_total,
        total_cost_usd=total_cost,
        cost_per_resolved_task=cost_per_fix,
        scope_discipline=discipline,
        mean_steps=mean_steps,
        mean_wall_time_sec=mean_time,
        resource_auc=_resource_auc(results),
        tool_call_totals=tool_totals,
        tokenizer_notes=sorted(tokenizers),
    )
