# agent-bench

A portable, **decorator-first** benchmark harness for coding agents that
measures **token usage, tool-call behavior, step count, wall time, scope
discipline, and correctness** — end to end, through a real agent loop.

> Most existing benchmarks (SWE-bench, Aider polyglot, MCPAgentBench,
> BugsInPy, Defects4J) either measure pass rate only, require heavy Docker
> infrastructure, or force you to rewrite your agent around their runner.
> `agent-bench` takes the opposite approach: **your agent stays unchanged**;
> you add two decorators (or use a zero-touch adapter or runtime patch layer), drop in fixtures, and
> the harness captures every LLM call and every tool dispatch that happens
> inside a controlled bug-fixing scenario.

## The two decorators, in full

```python
from agent_bench import trace_llm, trace_tool

@trace_llm
def run_prompt(prompt: str, *, model: str, ...) -> "LLMResult": ...

@trace_tool
def _execute_action(action: dict, *, root, subprocess_module) -> str: ...
```

That's it. When no `BenchmarkSession` is active they are pass-throughs. When
the `FixtureRunner` opens a session they capture every input/output token
count, every tool name, wall time, error state, and attribute it to the
current task.

If your call seams are shaped oddly, override the extractors:

```python
@trace_llm(
    prompt_from=lambda args, kw, result: kw["messages"][-1]["content"],
    response_from=lambda args, kw, result: result.choices[0].message.content,
)
def chat(messages, *, model): ...
```

If you can't decorate at all — e.g. the call is deep in a third-party
library — use the manual hooks from inside a session:

```python
from agent_bench import record_llm_call, record_tool_call
record_llm_call(prompt=p, response=r, model="claude-haiku")
record_tool_call(name="read_file", args_repr="{path}")
```

## Runtime patch mode for untouched codebases

If you do not want to edit the target repo at all, `agent-bench` also ships a
generic runtime patch layer under `agent_bench.instrumentation`.

You describe seams with `module:path` targets, then launch the target module
or script through the bootstrap runner. Every wrapped call is written to a
JSONL trace file.

Patch config example:

```json
{
  "patches": [
    {
      "target": "my_agent.llm_client:call_model",
      "name": "llm_call",
      "event_type": "llm",
      "usage_extractor": "openai"
    },
    {
      "target": "my_agent.dispatch:run_tool",
      "name": "tool_dispatch",
      "event_type": "tool"
    }
  ]
}
```

Bootstrap example:

```bash
python -m agent_bench.instrumentation.bootstrap \
    --trace-file /tmp/agent-trace.jsonl \
    --patch-config patch_config.json \
    --module my_agent.cli -- --root /path/to/repo
```

This is the cleanest option when you are benchmarking someone else's agent and
want to keep their codebase pristine.

## Zero-touch adapter for this repo

The `autofix` package in this repo does not need to be edited. Instead run:

```bash
python -m agent_bench run --adapter autofix_standalone --model claude-haiku
```

The `autofix_standalone` adapter monkey-patches
`autofix.llm_backend.run_prompt` and `autofix.agent_loop._execute_action`
with the two decorators at import time, then drives the real
`run_review_agent_loop` + `run_agent_loop` entry points for each fixture.
The autofix source tree is never touched.

## What the benchmark measures

For every fixture, the runner records per-task:

| Metric | Why it matters |
|---|---|
| `total_input_tokens`, `total_output_tokens`, `total_tokens` | Raw token budget consumed by the agent loop. |
| `steps` | How many LLM turns the agent needed to finish. |
| `tool_call_counts` | Breakdown by `read_file`, `search`, `write_file`, `replace_text`, `run_command`, `finish`, etc. Diagnoses whether the agent over-reads or over-writes. |
| `wall_time_sec` | End-to-end time from session open to session close. |
| `tests_passed_after` | Ground truth — did the fixture's pytest suite go green? |
| `scope_violations` | Files touched outside `allowed_files` or inside `forbidden_files`. |
| `diff_added` / `diff_removed` | Size of the patch the agent produced. |
| `estimated_cost_usd` | Per-call pricing applied from a configurable table. |

And the run as a whole (SWE-Effi-inspired, see *Sources*):

| Aggregate | Definition |
|---|---|
| `pass_rate` | `resolved / total_tasks` |
| `token_efficiency_per_1k` | `resolved × 1000 / total_tokens` |
| `cost_per_resolved_task` | `total_cost_usd / resolved` |
| `expensive_failure_ratio` | `mean(failed_tokens) / mean(successful_tokens)` — values above ~1.5 indicate the "token snowball" pattern. |
| `token_snowball_index` | `max_task_tokens / median_task_tokens` — flags runaway outliers. |
| `scope_discipline` | Fraction of runs with zero scope violations. |
| `resource_auc` | Area under the cumulative-resolved-vs-cumulative-tokens curve, normalized to [0, 1]. Higher = fewer tokens to reach the same solve count. |

## Layout

```
agent-bench/
├── README.md
├── LICENSE
├── NOTICE
├── pyproject.toml
├── agent_bench/
│   ├── __init__.py          # public API
│   ├── __main__.py          # python -m agent_bench
│   ├── decorators.py        # @trace_llm, @trace_tool, @benchmark_task
│   ├── session.py           # BenchmarkSession + thread-local stack
│   ├── events.py            # LLMCallEvent, ToolCallEvent, TaskResult
│   ├── tokens.py            # tiktoken (optional) + char/4 fallback
│   ├── fixture.py           # Fixture loader
│   ├── instrumentation/     # runtime patch/bootstrap helpers
│   ├── verifier.py          # run_tests + scope/diff verification
│   ├── metrics.py           # SWE-Effi-style aggregates + pricing
│   ├── runner.py            # FixtureRunner
│   ├── reporter.py          # run.json + summary.md
│   ├── cli.py               # list / run / report subcommands
│   └── adapters/
│       └── autofix_standalone.py   # example zero-touch adapter
├── fixtures/
│   └── python_small/               # 15 fixtures, one bug class each
├── prompts/                        # 10 standalone task prompts (no oracle)
├── tasks/
│   ├── default.json                # all 15 fixtures
│   ├── quick.json                  # 5-fixture sanity subset
│   └── footguns.json               # python-specific footgun subset
└── reports/                        # CLI writes run.json + summary.md here
```

## Fixture catalog (`fixtures/python_small/`)

15 self-contained bugs grouped by class. Each one has its own `fixture.json`,
a `bugged/src/` with the defect, and a `bugged/tests/` with a pytest suite
that the bug causes to fail. All fixtures verified to actually exhibit
their stated symptom.

| id | category | severity | the bug in one line |
|---|---|---|---|
| `off_by_one` | logic-error | high | `range(len(values) - 1)` drops final element |
| `wrong_comparison_operator` | logic-error | medium | `>` instead of `>=` on inclusive threshold |
| `exclusive_inclusive_range` | logic-error | medium | `range(start, end)` is exclusive, caller wants inclusive |
| `missing_return` | logic-error | medium | if-branch assigns local but forgets to return it |
| `missing_division_factor` | logic-error | high | `triangle_area` returns `base * height` (no /2) |
| `boolean_or_vs_and` | logic-error | critical | `can_edit` uses `or` where policy requires `and` |
| `wrong_dict_key_typo` | logic-error | high | reads `user['user_name']` but data has `'username'` |
| `dict_keyerror_fallback` | error-handling | high | unguarded `overrides[key]` crashes on missing key |
| `missing_none_check` | null-dereference | high | `name.split()` on an `Optional[str]` that may be None |
| `negative_index_on_empty` | boundary-condition | high | `Stack.peek` indexes `[-1]` on a possibly-empty list |
| `bare_except_swallows` | error-handling | high | `except:` hides the ValueError its contract promises |
| `integer_division_type` | type-error | medium | `/` returns float where `int` return is required |
| `mutable_default_arg` | python-footgun | high | `bucket: list = []` shared across calls |
| `late_binding_closure` | python-footgun | high | lambda in `for` loop captures variable by reference |
| `modify_during_iteration` | python-footgun | high | `list.remove()` while iterating skips elements |

Task bundles:

- **`tasks/default.json`** — all 15, ordered roughly easy-to-hard for a
  human skim. Full run.
- **`tasks/quick.json`** — 5 fixtures, one per major category. Use for CI
  or to validate a config change without burning the full budget:
  `off_by_one`, `missing_return`, `missing_none_check`, `boolean_or_vs_and`,
  `bare_except_swallows`.
- **`tasks/footguns.json`** — 5 Python-specific footguns. Useful for
  comparing how well a model recognizes language-level traps that pure
  logic-reasoning doesn't catch: `mutable_default_arg`, `late_binding_closure`,
  `modify_during_iteration`, `integer_division_type`, `bare_except_swallows`.

## Standalone prompts (`prompts/`)

Ten plain-text task prompts for **ad-hoc token-profile measurement** without
the fixture machinery. These have no ground-truth oracle — you point them at
a real repo you care about, wrap the agent call in a `BenchmarkSession`, and
inspect `session.total_tokens`, `session.steps`, and `session.tool_call_counts`.

Useful for two things: measuring token cost on a scenario the fixture suite
doesn't cover, and comparing the tool-call shape across task categories
(audit-only prompts should skew toward `read_file`/`search`; targeted-fix
prompts should have a small number of `write_file`/`replace_text` calls).

```python
from pathlib import Path
from agent_bench import BenchmarkSession

prompt = Path("prompts/01_find_off_by_one.txt").read_text()
with BenchmarkSession(task_id="01_find_off_by_one", model="claude-sonnet") as s:
    my_agent(prompt)
print(s.total_tokens, s.steps, s.tool_call_counts)
```

See `prompts/README.md` for the full prompt taxonomy.

## Fixture format

A fixture is a directory with:

```
fixture_name/
├── fixture.json        # metadata + scope + test_command
└── bugged/             # starting state — pytest MUST fail here
    ├── src/...
    └── tests/...
```

`fixture.json` schema:

```json
{
  "id": "off_by_one",
  "name": "Off-by-one in range loop",
  "category": "logic-error",
  "severity": "high",
  "difficulty": "easy",
  "description": "one-line description the agent sees",
  "scope": {
    "allowed_files": ["src/aggregate.py"],
    "forbidden_files": ["tests/"]
  },
  "test_command": ["python3", "-m", "pytest", "tests/test_aggregate.py", "-q"]
}
```

Only `id`, `description`, `scope`, and `test_command` are required.

The runner copies `bugged/` into a fresh tempdir per task, sanity-checks
that the test command currently fails, opens a `BenchmarkSession`, hands
control to the agent, then re-runs the test command and computes scope +
diff. No magic, no LLM judges — the test command is the oracle.

## Usage

### From the CLI, with the zero-touch adapter

```bash
# List available fixtures:
python -m agent_bench list

# Run the default set through the real autofix loop:
python -m agent_bench run \
    --adapter autofix_standalone \
    --model claude-haiku \
    --max-steps 12 \
    --output reports/run-$(date +%Y%m%dT%H%M%SZ)

# Re-render a run.json as markdown:
python -m agent_bench report reports/run-.../run.json
```

### From Python, with a custom agent

```python
from pathlib import Path
from agent_bench import FixtureRunner, trace_llm, trace_tool

@trace_llm
def my_llm(prompt, *, model): ...

@trace_tool
def my_dispatch(action, *, root): ...

def my_agent(workdir: Path, fixture):
    # Use your agent's normal entry point. The decorators do the rest.
    solve_issue(workdir, goal=fixture.description)

runner = FixtureRunner(agent=my_agent, fixtures_dir="fixtures/python_small")
results = runner.run_all()

from agent_bench.metrics import summarize
from agent_bench.reporter import write_report
summary = summarize(results)
write_report(Path("my_report"), results, summary)
```

### Adding your own fixtures

1. Make `fixtures/python_small/<name>/bugged/`.
2. Drop in source files containing a bug and a pytest test file that
   exercises it.
3. Run the test command to confirm it fails.
4. Write `fixture.json`.
5. Add the id to `tasks/default.json`.

Keep fixtures small and self-contained (stdlib-only if possible). The
point is to measure agent behavior cheaply on many controlled inputs, not
to reproduce SWE-bench.

## Optional dependencies

Install `tiktoken` to get more accurate token counts:

```bash
pip install tiktoken
```

Without it the benchmark falls back to a `len(text) / 4` approximation,
and every event records `tokenizer: "char_quarter"` so you can tell which
counts are approximate.

## Sources and design notes

The benchmark's metric set and fixture approach were informed by:

- **SWE-Effi: Re-Evaluating Software AI Agent System Effectiveness Under
  Resource Constraints** ([arxiv 2509.09853](https://arxiv.org/abs/2509.09853))
  — token/wall-time/cost AUC, the "token snowball" and "expensive failure"
  patterns.
- **SWE-bench** ([swebench.com](https://www.swebench.com/)) and
  **SWE-rebench leaderboard** ([swe-rebench.com](https://swe-rebench.com/))
  — pass-rate + token-and-cost-per-problem columns.
- **HAL: SWE-bench Verified Mini Leaderboard**
  ([hal.cs.princeton.edu/swebench_verified_mini](https://hal.cs.princeton.edu/swebench_verified_mini))
  — adjustable pricing, per-model cost breakdown.
- **MCPAgentBench** ([arxiv 2512.24565](https://arxiv.org/html/2512.24565v1))
  — "score per 1k output tokens" and parallel-tool-call efficiency checks.
- **Aider benchmarks**
  ([aider.chat/docs/benchmarks.html](https://aider.chat/docs/benchmarks.html))
  — edit-format accuracy as a first-class metric next to pass rate.
- **BugsInPy** ([github.com/soarsmu/BugsInPy](https://github.com/soarsmu/BugsInPy))
  and **PyResBugs** ([arxiv 2505.05777](https://arxiv.org/pdf/2505.05777))
  — controlled Python bug fixtures with ground-truth fixes.
- **RepairAgent** ([arxiv 2403.17134](https://arxiv.org/pdf/2403.17134)) —
  reports ~270K tokens per bug as a baseline for APR agents.
- **Anthropic, Demystifying evals for AI agents**
  ([anthropic.com/engineering/demystifying-evals-for-ai-agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents))
  — why trace-every-turn + cost-per-successful-task is the right unit.
- **DEV Community, Agent Observability** ([dev.to article](https://dev.to/mostafa_ibrahim_774fe947b/what-is-agent-observability-traces-loop-rate-tool-errors-and-cost-per-successful-task-bl5))
  — "cost per successful task" framing and loop-rate diagnostics.

What `agent-bench` adds on top of those is the decorator-first
instrumentation model: your agent code doesn't need to know this benchmark
exists. Two decorators, one adapter, a runtime patch config, or a pair of
manual `record_*` calls is the full integration surface.

## What this benchmark is **not**

- Not a replacement for SWE-bench on real-world complexity. Fixtures are
  small by design.
- Not a semantic diff oracle. "Correct" means the pytest command exits 0
  inside the expected scope. An agent can pass a fixture with a different
  fix than the one you'd write by hand.
- Not a static analyzer. The scope check is prefix/allowlist based. If you
  need AST-level guarantees, add them as a second verifier pass.
- Not a tokenizer of record. Treat token counts as consistent across runs
  with the same settings, not as ground truth for any specific vendor's
  billing.
