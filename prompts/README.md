# Standalone prompts

These are plain-text task prompts intended to be fed **directly** to a coding
agent for ad-hoc token-profile measurement. They are not fixtures — there is
no ground-truth verification, no bugged/ directory, no pytest oracle. Each
file describes a realistic agent task at roughly the difficulty level of a
small code review or targeted bug fix.

## How to use

Wrap the prompt in a `BenchmarkSession` and feed it to your agent:

```python
from pathlib import Path
from agent_bench import BenchmarkSession

prompt = Path("prompts/01_find_off_by_one.txt").read_text()

with BenchmarkSession(task_id="01_find_off_by_one", model="claude-sonnet") as s:
    my_agent(prompt)

print(f"tokens: {s.total_tokens}, steps: {s.steps}, tools: {s.tool_call_counts}")
```

You get the same per-call telemetry the `FixtureRunner` gives you, without
the test harness or scope verification — useful when you want to measure the
raw token cost of a prompt on a real repo you care about, not a controlled
fixture.

## Prompt taxonomy

The prompts span four categories so you can look at how token usage varies
with task shape, not just difficulty:

| # | File | Category | Expected agent shape |
|---|---|---|---|
| 01 | `01_find_off_by_one.txt` | audit-then-fix | read → search → edit → verify |
| 02 | `02_add_null_guard.txt` | targeted fix | read → edit → verify |
| 03 | `03_replace_bare_except.txt` | targeted fix | read → edit → verify |
| 04 | `04_find_mutable_default.txt` | audit-only | read → search → report |
| 05 | `05_tighten_dict_lookup.txt` | targeted fix | read → edit → verify |
| 06 | `06_dedupe_list_comprehension.txt` | refactor | read → edit → verify |
| 07 | `07_detect_dead_branch.txt` | audit-only | read → search → report |
| 08 | `08_fix_resource_leak.txt` | targeted fix | read → edit → verify |
| 09 | `09_audit_role_check.txt` | audit-then-fix | read → search → edit → verify |
| 10 | `10_pass_empty_list_test.txt` | targeted fix with tests | read → edit → run tests |

Audit-only prompts should produce *fewer* `write_file`/`replace_text` calls —
a good agent loop spends those tokens on `read_file`/`search` instead. If you
see a roughly uniform tool-call distribution across the four categories, that
is itself a signal.
