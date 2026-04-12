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
| [06_e2e_claude_code.py](06_e2e_claude_code.py) | **Real e2e**: Claude Code CLI solving fixtures | Full pipeline + real API |

Examples 01-05 use fake/dummy agents — no API keys needed.
Example 06 uses the real Claude Code CLI and requires authentication.

### End-to-end with Claude Code CLI

```bash
# Requires: claude CLI installed and authenticated
PYTHONPATH=. python examples/06_e2e_claude_code.py
```

This runs Claude Code against a real fixture (`off_by_one` by default),
captures exact token usage from Claude's JSON output, and produces a
full `run.json` + `summary.md` report. Edit `FIXTURES_TO_RUN` in the
script to benchmark more fixtures. Budget is capped at $0.10/fixture.
