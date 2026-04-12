# Integrating agent-bench into your repo

agent-bench instruments your agent's LLM and tool calls, runs it against
fixture-based bug tasks, and produces cost/quality reports. There are five
integration paths depending on how much control you have over the agent
source code and how you prefer to invoke the benchmark.

```bash
pip install -e .          # from the agent-bench repo root
agent-bench list          # verify fixtures load
```

---

## Path 1: Source-level decorators

Use this when you **own the agent source** and can place decorators on the
LLM and tool-dispatch functions directly.

```python
from agent_bench.decorators import trace_llm, trace_tool

@trace_llm
def call_llm(prompt: str, *, model: str = "gpt-4") -> str:
    """Your existing LLM wrapper -- no changes needed inside."""
    return openai_client.chat(model=model, messages=[{"role": "user", "content": prompt}])

@trace_tool
def execute_action(action: dict, *, root: str) -> str:
    """Your existing tool dispatcher."""
    if action["action"] == "read_file":
        return Path(root, action["path"]).read_text()
    # ...
```

For non-standard argument shapes, pass explicit extractors:

```python
@trace_llm(
    prompt_from=lambda args, kwargs, result: kwargs["messages"][-1]["content"],
    model_from=lambda args, kwargs, result: kwargs.get("engine", "unknown"),
)
def chat(messages: list, engine: str = "gpt-4") -> dict:
    ...
```

### Import-order safety (lazy decorators)

Decorators perform **no imports of `agent_bench.session` or
`agent_bench.events` at decoration time**. All heavy imports happen lazily
at call time inside the wrapper. This means you can safely write:

```python
# my_agent/llm.py -- imported before agent_bench is on sys.path
from agent_bench.decorators import trace_llm

@trace_llm
def call_model(prompt):
    ...
```

When no `BenchmarkSession` is active the decorator is a transparent
passthrough with negligible overhead (a single `is None` check).

---

## Path 2: Exact token reporting

By default agent-bench **estimates** token counts from character lengths.
When your LLM provider returns real usage data, you can report exact counts
through two mechanisms.

### 2a. `usage_from` on `@trace_llm`

Pass a callable that extracts token counts from the call's arguments and
return value:

```python
from agent_bench.decorators import trace_llm

def _extract_usage(args, kwargs, result):
    """Return a dict with prompt_tokens and completion_tokens."""
    return {
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
    }

@trace_llm(usage_from=_extract_usage)
def call_openai(messages: list, *, model: str = "gpt-4"):
    return openai_client.chat.completions.create(model=model, messages=messages)
```

If `usage_from` raises an exception or returns an incomplete dict, the
decorator silently falls back to estimation.

### 2b. Explicit kwargs on `record_llm_call`

When decorating the seam is not practical (e.g. the LLM call lives inside
a third-party library), use the imperative API:

```python
from agent_bench.decorators import record_llm_call

response = third_party_llm(prompt="Fix the bug", model="claude-sonnet")

record_llm_call(
    prompt="Fix the bug",
    response=response.text,
    model="claude-sonnet",
    wall_time_sec=1.23,
    prompt_tokens=response.usage.input_tokens,
    completion_tokens=response.usage.output_tokens,
    token_source="exact",
)
```

### The `token_source` field

Every `LLMCallEvent` carries a `token_source` field (default `"estimated"`).
When exact tokens are supplied -- via `usage_from` or the explicit kwargs --
the field is set to `"exact"`. Downstream reports can use this to
distinguish measured counts from heuristic estimates:

```python
for event in session.llm_calls:
    if event.token_source == "exact":
        print(f"Step {event.step}: {event.input_tokens} in, {event.output_tokens} out (exact)")
```

---

## Path 3: External adapter loading

An adapter is a Python module that exposes a `build_agent(model, max_steps,
timeout)` callable and an optional `install()` function. The CLI resolves
adapter strings using three strategies tried in order:

### Strategy 1 -- Short name (built-in or importable module)

```bash
agent-bench run --adapter example_adapter
```

The CLI tries `importlib.import_module("example_adapter")` first, then
falls back to `agent_bench.adapters.example_adapter`. The default callable
attribute is `build_agent`.

### Strategy 2 -- Dotted module with `:attr`

```bash
agent-bench run --adapter mycompany.agents.bench:create_agent
```

Splits on the last `:` into module path (`mycompany.agents.bench`) and
attribute name (`create_agent`). The module is imported via
`importlib.import_module`.

### Strategy 3 -- File path

```bash
agent-bench run --adapter ./adapters/my_adapter.py
agent-bench run --adapter /abs/path/adapter.py:custom_builder
```

Any string containing `/`, `\`, or ending with `.py` is treated as a file
path. Relative paths resolve against the current working directory. An
optional `:attr` suffix selects the callable (default `build_agent`).

### Adapter module contract

```python
# my_adapter.py
from pathlib import Path
from agent_bench.fixture import Fixture

def install():
    """Optional. Called once before any fixtures run.
    Use this to monkey-patch or register instrumentation."""
    pass

def build_agent(model: str | None, max_steps: int, timeout: int):
    """Return an AgentCallable: (workdir: Path, fixture: Fixture) -> None."""
    def agent(workdir: Path, fixture: Fixture) -> None:
        # Your agent logic here
        ...
    return agent
```

---

## Path 4: External fixture loading

### The `--fixture-loader` flag

Override the default `load_fixtures()` by pointing to a custom loader:

```bash
agent-bench run \
    --adapter my_adapter \
    --fixture-loader mypackage.loaders:load_from_s3
```

The loader must accept a single `Path` argument and return a `FixtureSet`:

```python
# mypackage/loaders.py
from pathlib import Path
from agent_bench.fixture import Fixture, FixtureSet

def load_from_s3(fixtures_dir: Path) -> FixtureSet:
    """Download fixtures from S3, return a FixtureSet."""
    fixtures = []
    for item in download_fixtures(fixtures_dir):
        fixtures.append(Fixture(
            root=item.local_path,
            data=item.metadata,
            _bugged_dir_override=item.bugged_path,  # override bugged/ location
        ))
    return FixtureSet(fixtures)
```

### Programmatic fixture loading via `RunnerConfig`

```python
from pathlib import Path
from agent_bench.runner import FixtureRunner, RunnerConfig

config = RunnerConfig(
    fixture_loader=my_custom_loader,   # (Path) -> FixtureSet
)
runner = FixtureRunner(
    agent=my_agent,
    fixtures_dir=Path("./fixtures"),
    config=config,
)
results = runner.run_all()
```

When `fixture_loader` is `None` (the default), the runner calls the
built-in `load_fixtures()`.

### `bugged_dir` override

The `Fixture` dataclass accepts `_bugged_dir_override` to point the
runner at a non-standard bugged directory:

```python
from agent_bench.fixture import Fixture

fixture = Fixture(
    root=Path("/fixtures/task_1"),
    data={"id": "task_1", "description": "...", "scope": {}, "test_command": ["pytest"]},
    _bugged_dir_override=Path("/tmp/custom_bugged"),
)
assert fixture.bugged_dir == Path("/tmp/custom_bugged")
```

### Verification schema (named test steps)

Fixtures can define ordered verification steps in `fixture.json` instead of
a single `test_command`. Each step has a name and a command (string or list):

```json
{
  "id": "multi_step_task",
  "description": "Requires lint + test",
  "scope": { "allowed_files": ["src/app.py"] },
  "test_command": ["pytest", "-q"],
  "verification": [
    { "name": "lint", "command": "flake8 src/" },
    { "name": "unit_tests", "command": ["pytest", "tests/", "-q"] },
    { "name": "type_check", "command": "mypy src/" }
  ]
}
```

When `verification` is present and non-empty the runner executes each step
in order (string commands are split with `shlex.split`). Execution stops on
the first failure. When `verification` is empty or absent, the runner falls
back to `test_command`.

---

## Path 5: Local integration CLI (`run-python`)

The `run-python` subcommand is an alias for `run` that accepts `--agent`
instead of `--adapter`. It is designed for quick local runs:

```bash
# Run your agent module against the default fixtures
agent-bench run-python --agent myagent.solver:build_agent --model gpt-4

# With a custom fixture directory and specific tasks
agent-bench run-python \
    --agent ./my_adapter.py \
    --fixtures ./my_fixtures \
    --only off_by_one,missing_return \
    --model claude-sonnet \
    --timeout 600

# Using --module to run a script via runpy
agent-bench run-python \
    --agent example_adapter \
    --module my_agent \
    -- --verbose --max-retries 3

# Using a task bundle
agent-bench run-python \
    --agent myagent:build_agent \
    --bundle quick \
    --model gpt-4
```

The `--agent` flag supports the same three resolution strategies as
`--adapter` (short name, dotted module:attr, file path). All other flags
(`--fixtures`, `--only`, `--bundle`, `--timeout`, `--fixture-loader`, etc.)
work identically to the `run` subcommand.

---

## Protocol helpers

The `agent_bench.protocol` module provides lightweight primitives for
adapters that enforce "inspect before finish" or "verify before finish"
policies. It has **zero dependencies** on session, runner, or events.

```python
from agent_bench.protocol import ToolCategory, require_inspection, require_verification, categorize_tool

# Define your tool categories
TOOL_CATEGORIES = {
    "read_file": ToolCategory.inspection,
    "list_dir": ToolCategory.inspection,
    "write_file": ToolCategory.edit,
    "run_tests": ToolCategory.verification,
}

# In your agent loop, check gates before allowing "finish"
tool_calls = [
    {"name": "write_file", "args": {"path": "src/app.py", "content": "..."}},
]

if require_inspection(tool_calls, TOOL_CATEGORIES):
    print("Agent must read files before finishing")

if require_verification(tool_calls, TOOL_CATEGORIES):
    print("Agent must run tests before finishing")

# Classify a single tool
category = categorize_tool("run_tests", TOOL_CATEGORIES)
assert category == ToolCategory.verification
```

Both `require_inspection` and `require_verification` return `True` when the
relevant category is **absent** from the tool call list (meaning the gate
is not yet satisfied). An empty tool call list always returns `True`.

---

## Migration note for downstream repos

If your repo previously used custom glue code to integrate with agent-bench,
the following features likely replace it:

| Old pattern | Replacement | What to delete |
|---|---|---|
| Manual monkey-patching of LLM functions to count tokens | `@trace_llm(usage_from=...)` or `record_llm_call(prompt_tokens=..., completion_tokens=...)` (Path 2) | Your token-counting wrapper and any `tiktoken` setup code used solely for benchmarking |
| Custom adapter-loading scripts that `importlib`-load files | Built-in 3-strategy resolver via `--adapter ./path.py:attr` (Path 3) | Your custom `load_adapter.py` or shell wrapper scripts |
| Fixture download/transform scripts that produce the standard layout | `--fixture-loader mypackage:load` or `RunnerConfig(fixture_loader=...)` (Path 4) | Your fixture preprocessing pipeline, provided the loader returns a `FixtureSet` |
| Wrapper scripts that `cd` into workdir and `python -m your_agent` | `agent-bench run-python --agent your_agent` with `--module` (Path 5) | Your shell wrapper scripts and Makefile targets for running benchmarks |
| Hand-rolled "did the agent inspect files?" checks in adapter code | `from agent_bench.protocol import require_inspection` (Protocol helpers) | Your custom inspection-gate logic |
| Lazy-import hacks to avoid circular imports with decorators | Decorators are now import-order-safe by default (Path 1) | `try/except ImportError` blocks and conditional decorator application |

After migrating, run `agent-bench list` to verify fixtures load, then
`agent-bench run --adapter <your_adapter>` to confirm instrumentation still
captures events.
