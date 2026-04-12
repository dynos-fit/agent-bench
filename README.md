# agent-bench

A portable, **session-first** benchmark harness for coding agents that
measures **token usage, tool-call behavior, step count, wall time, scope
discipline, and correctness** — end to end, through a real agent loop.

> Most existing benchmarks (SWE-bench, Aider polyglot, MCPAgentBench,
> BugsInPy, Defects4J) either measure pass rate only, require heavy Docker
> infrastructure, or force you to rewrite your agent around their runner.
> `agent-bench` takes the opposite approach: **your agent stays unchanged**.
> Add two decorators, record events manually from inside the seam, or drop in
> a JSON patch config — whichever fits — and the harness captures every LLM
> call and every tool dispatch that happens inside a controlled bug-fixing
> scenario.

## Three ways to instrument

`agent-bench` has one core idea — every LLM call and every tool dispatch is
recorded into a `BenchmarkSession` as a canonical `LLMCallEvent` or
`ToolCallEvent` — and three integration surfaces on top of it. Pick the one
that fits your codebase; metrics, reports, and scoring don't care which.

| Option | Edit agent source? | Best for |
|---|---|---|
| [Decorators](#option-1--the-two-decorators) (`@trace_llm`, `@trace_tool`) | Yes (two lines) | Your own agent. Cleanest. |
| [Manual hooks](#option-2--manual-recording) (`record_llm_call` / `record_tool_call`) | Yes (imperative) | When the seam is deep in a third-party library. |
| [Runtime patches](#option-3--runtime-patch-for-untouched-codebases) (JSON config) | **No** | Benchmarking someone else's agent without editing it. |

All three paths populate the same events through the same
`BenchmarkSession`, flow into the same `TaskResult`, and produce the same
`run.json` / `summary.md` output.

## Option 1 — The two decorators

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

For exact token reporting (instead of estimation), pass a `usage_from` callable:

```python
@trace_llm(usage_from=lambda args, kw, result: {
    "prompt_tokens": result.usage.input_tokens,
    "completion_tokens": result.usage.output_tokens,
})
def call_llm(prompt, *, model): ...
```

When `usage_from` returns a dict with token counts, the event records
`token_source: "exact"` instead of `"estimated"`, and `count_tokens`
estimation is skipped entirely.

**Import-order safety:** The decorators use lazy imports internally, so
they can be applied in modules that are imported before `agent_bench` is
on `sys.path`. At decoration time, zero heavy imports occur. At call time,
the recording machinery is imported on first use.

## Option 2 — Manual recording

When you can't decorate at all — e.g. the call lives inside a third-party
library you don't want to wrap — use the manual hooks from inside a session:

```python
from agent_bench import record_llm_call, record_tool_call

record_llm_call(prompt=p, response=r, model="claude-haiku")
record_tool_call(name="read_file", args_repr="{path}")

# With exact token counts (skips estimation):
record_llm_call(
    prompt=p, response=r, model="claude-haiku",
    prompt_tokens=150, completion_tokens=80, token_source="exact",
)
```

Both are no-ops outside a session, so they're safe to leave in production
code.

## Option 3 — Runtime patch for untouched codebases

If the target repo can't be edited at all, describe its seams in a JSON
config and `agent-bench` rewrites the target functions at runtime. Inside a
session, every patched call produces a canonical `LLMCallEvent` /
`ToolCallEvent` that flows into `TaskResult`, `run.json`, and `summary.md`
exactly like a decorated call. The JSON patch config is the only surface
that touches the target's code.

### Patch config

```json
{
  "patches": [
    {
      "target": "my_agent.llm_client:call_model",
      "name": "llm_call",
      "event_type": "llm",
      "usage_extractor": "openai",
      "prompt_arg": "prompt",
      "response_from": "content"
    },
    {
      "target": "my_agent.dispatch:run_tool",
      "name": "tool_dispatch",
      "event_type": "tool"
    }
  ]
}
```

Spec fields:

| field | purpose |
|---|---|
| `target` | `module:attribute` — the callable to wrap. Dotted attribute chains supported (`pkg.mod:Class.method`). |
| `name` | Label recorded on the event. Defaults to `target`. |
| `event_type` | `"llm"` or `"tool"` — picks `LLMCallEvent` vs `ToolCallEvent`. Omit for debug-only JSONL. |
| `usage_extractor` | `"openai"`, `"anthropic"`, or `"generic_dict"`. When set, the tracer prefers the SDK's own `usage` counts and tags the event's `tokenizer` field with `sdk:openai` / `sdk:anthropic` / `sdk:generic_dict`. |
| `prompt_arg` | String (kwarg name) or int (positional index) — which arg holds the prompt text. Optional; falls back to duck-typed defaults (`kwargs["prompt"]`, `args[0]`, `messages[-1]["content"]`). |
| `response_from` | Attribute name on the result that holds the response text (e.g. `"content"`, `"text"`, `"stdout"`). Optional; falls back to duck-typed lookups. |

### Plumbed through the CLI (recommended)

```bash
python -m agent_bench run \
    --adapter example_adapter \
    --patch-config patch_config.json \
    --module my_agent.cli \
    --model claude-haiku
```

`--module` is what actually points the run at real target code:
`example_adapter`'s `install()` is a no-op, so `--adapter example_adapter
--patch-config ...` on its own does not benchmark any external target.
Pair it with `--module <target_module>` (or `--script <path>`) to execute
the target under each fixture's `BenchmarkSession`, optionally forwarding
trailing arguments after `--`. The patch is applied inside the session
and restored before it exits, so events land in `run.json` alongside
everything else. A missing or unreadable patch config exits with code 2
before the fixture loop starts.

### Or from Python

```python
from pathlib import Path
from agent_bench.runner import FixtureRunner, RunnerConfig

runner = FixtureRunner(
    agent=my_agent,
    fixtures_dir="fixtures/python_small",
    config=RunnerConfig(patch_config_path=Path("patch_config.json")),
)
results = runner.run_all()
```

### Standalone bootstrap (no fixtures)

For a one-off trace of a target script or module outside the fixture runner:

```bash
python -m agent_bench.instrumentation.bootstrap \
    --patch-config patch_config.json \
    --task-id my-adhoc-run \
    --trace-file /tmp/agent-trace.json \
    --module my_agent.cli -- --root /path/to/repo
```

The bootstrap wraps the target's `runpy.run_module` / `run_path` call in a
`BenchmarkSession`. If `--trace-file` is supplied, the session's
`llm_calls` and `tool_calls` are written as a single JSON array of
canonical event dicts after the run exits.

### Guarantees

The runtime patch path upholds four invariants worth naming up front:

- **Alias-safe.** If you patch `mod_a:f` and another module already did
  `from mod_a import f` before the patch was applied, the patch walks
  `sys.modules` and rebinds every import of the target. No silent
  drop-through.
- **Atomic.** A batch of patches either applies fully or not at all. If any
  spec fails to resolve or rebind, no module attribute is left mutated.
  `PatchHandle.restore()` unwinds every rebind in reverse.
- **Transparent.** A failing recorder never propagates into the wrapped
  call. The wrapped function's return value or original exception always
  passes through unchanged — even if the JSONL write fails, the session
  raises, or the token counter crashes.
- **Size-only.** Neither the session path nor the optional JSONL debug path
  persists `repr(result)`, response bodies, or full tracebacks. The only
  error detail retained is `f"{type(exc).__name__}: {exc}"`.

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
│   ├── __init__.py                  # public API
│   ├── __main__.py                  # python -m agent_bench
│   ├── decorators.py                # @trace_llm, @trace_tool, @benchmark_task
│   ├── session.py                   # BenchmarkSession + thread-local stack
│   ├── events.py                    # LLMCallEvent, ToolCallEvent, TaskResult
│   ├── tokens.py                    # tiktoken (optional) + char/4 fallback
│   ├── fixture.py                   # Fixture loader
│   ├── instrumentation/
│   │   ├── _record.py               # shared recorder helpers (one source of truth)
│   │   ├── core.py                  # traced(), apply_patch_specs(), PatchHandle
│   │   ├── _runpy.py                # shared runpy helper (sys.argv save/restore)
│   │   └── bootstrap.py             # standalone `python -m ...bootstrap` launcher
│   ├── verifier.py                  # run_tests + scope/diff verification
│   ├── metrics.py                   # SWE-Effi-style aggregates + pricing
│   ├── runner.py                    # FixtureRunner, RunnerConfig (--patch-config plumbs in here)
│   ├── reporter.py                  # run.json + summary.md
│   ├── protocol.py                  # optional coding-agent helpers (ToolCategory, require_inspection)
│   └── cli.py                       # list / run / run-python / report subcommands
├── fixtures/
│   └── python_small/                # 15 fixtures, one bug class each
├── prompts/                         # 10 standalone task prompts (no oracle)
├── tasks/
│   ├── default.json                 # all 15 fixtures
│   ├── quick.json                   # 5-fixture sanity subset
│   └── footguns.json                # python-specific footgun subset
├── docs/
│   └── INTEGRATION.md               # downstream integration guide (5 paths + migration note)
└── reports/                         # CLI writes run.json + summary.md here
```

`instrumentation/_record.py` holds the only event-building code path: both
`@trace_llm` / `@trace_tool` and the runtime-patch `traced()` wrapper
delegate to it. Token counting, tokenizer tagging, and the degraded-event
fallback all live there.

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

Task bundles (use with `--bundle`):

```bash
# Run the quick sanity bundle (5 fixtures)
python -m agent_bench run --adapter example_adapter --module my_agent.cli \
  --patch-config patch_config.json --bundle quick

# Run only specific tasks from the default bundle
python -m agent_bench run --adapter example_adapter --module my_agent.cli \
  --patch-config patch_config.json --bundle default --only off_by_one,missing_return
```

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

`--bundle` accepts a bundle name (resolves to `tasks/<name>.json`) or a direct
file path. When combined with `--only`, the effective filter is the intersection
of the bundle's task list and the `--only` IDs.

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

Alternatively, fixtures can use named verification steps instead of a
single `test_command`:

```json
{
  "verification": [
    {"name": "unit tests", "command": ["python3", "-m", "pytest", "tests/", "-q"]},
    {"name": "type check", "command": "mypy src/ --strict"}
  ]
}
```

String commands are parsed via `shlex.split()` (no shell expansion).
Steps run in order; the first failure stops execution. Step names appear
in the report. When both `test_command` and `verification` are present,
`verification` takes precedence.

The runner copies `bugged/` into a fresh tempdir per task, sanity-checks
that the test command currently fails, opens a `BenchmarkSession`, hands
control to the agent, then re-runs the test command and computes scope +
diff. No magic, no LLM judges — the test command is the oracle.

## Usage

### From the CLI

`--adapter` accepts multiple formats for loading adapters:

```bash
# Built-in adapter (short name):
python -m agent_bench run --adapter example_adapter ...

# Fully-qualified module (your own package):
python -m agent_bench run --adapter mypkg.adapters.my_adapter ...

# Module with explicit callable (colon syntax):
python -m agent_bench run --adapter mypkg.module:my_build_agent ...

# File path with callable:
python -m agent_bench run --adapter ./my_adapter.py:build_agent ...
```

There's also a `run-python` alias for local integration without the
adapter vocabulary:

```bash
python -m agent_bench run-python --agent mypkg.module:build_agent \
    --fixtures path/to/fixtures
```

For external fixture formats, use `--fixture-loader` to provide a custom
loader callable:

```bash
python -m agent_bench run --adapter my_adapter \
    --fixture-loader mypkg.loader:load_fixtures \
    --fixtures path/to/custom/tasks
```

```bash
# List available fixtures:
python -m agent_bench list

# Run the default set against an external target module, wrapping its LLM
# seam at runtime via --patch-config (Option 3). --module points the run
# at real target code; example_adapter's install() is a no-op, so the
# adapter flag alone does not benchmark anything external:
python -m agent_bench run \
    --adapter example_adapter \
    --patch-config patch_config.json \
    --module my_agent.cli \
    --model claude-haiku \
    --max-steps 12 \
    --output reports/run-$(date +%Y%m%dT%H%M%SZ) \
    -- --root <target_workdir>

# Or point at a script file instead of a module:
python -m agent_bench run \
    --adapter example_adapter \
    --patch-config patch_config.json \
    --script path/to/my_agent/entry.py \
    --model claude-haiku

# Re-render a run.json as markdown:
python -m agent_bench report reports/run-.../run.json
```

Anything after a trailing `--` is forwarded verbatim to the target's
`sys.argv` inside each fixture's `BenchmarkSession`. `--patch-config` is
validated before the fixture loop runs: a missing file exits with code 2
and prints a clear error; a bad JSON payload fails fast on the first
fixture.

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

When a runtime-patch spec sets `usage_extractor` and the SDK reports real
token counts in its response, those counts override the local estimate and
the event's `tokenizer` field is tagged `sdk:openai` / `sdk:anthropic` /
`sdk:generic_dict` so `metrics.summarize()` can surface the source in
`tokenizer_notes`.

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

What `agent-bench` adds on top of those is the session-first
instrumentation model: a single canonical `LLMCallEvent` / `ToolCallEvent`
schema, one shared recorder in `instrumentation/_record.py`, and four
integration surfaces (decorators, manual hooks, runtime patches, adapters)
that all feed the same metrics pipeline. Your agent code doesn't need to
know this benchmark exists.

## Optional: coding-agent protocol helpers

`agent_bench.protocol` provides small reusable helpers for common
coding-agent enforcement patterns — without coupling to the runner or
session:

```python
from agent_bench.protocol import ToolCategory, require_inspection, categorize_tool

CATEGORIES = {
    "read_file": ToolCategory.inspection,
    "search": ToolCategory.inspection,
    "write_file": ToolCategory.edit,
    "run_tests": ToolCategory.verification,
}

# In your agent loop, before allowing "finish":
if not require_inspection(tool_calls, CATEGORIES):
    raise ValueError("Must inspect at least one file before finishing")
```

## Integrating agent-bench into your repo

For a complete guide covering source-level decorators, exact-token
reporting, external adapter loading, external fixture loading, and the
local-integration CLI mode, see **[docs/INTEGRATION.md](docs/INTEGRATION.md)**.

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
- Not a capture-everything logger. Runtime patches record sizes and short
  error strings only — never response bodies or full tracebacks — so trace
  files are safe to commit to CI artifacts.
