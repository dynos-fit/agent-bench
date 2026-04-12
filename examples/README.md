# Examples

Run any example from the repo root. If `agent_bench` isn't installed as a
package, set `PYTHONPATH`:

```bash
# If installed (pip install -e .):
python examples/01_basic_session.py

# Or from the repo root without installing:
PYTHONPATH=. python examples/01_basic_session.py
```

| Example | What it shows | Complexity |
|---|---|---|
| [01_basic_session.py](01_basic_session.py) | Open a session, record calls manually, read metrics | Simplest possible |
| [02_decorators.py](02_decorators.py) | `@trace_llm` + `@trace_tool` on a fake agent loop | 2 decorators |
| [03_exact_tokens.py](03_exact_tokens.py) | Exact token counts via `usage_from` and explicit kwargs | Decorator + manual |
| [04_run_fixture.py](04_run_fixture.py) | Run a real fixture with `FixtureRunner` and a dummy agent | Full pipeline |
| [05_external_adapter.py](05_external_adapter.py) | Write + load an external adapter via file path | Adapter contract |

All examples use fake/dummy agents — no API keys or real LLM calls needed.
