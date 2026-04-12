#!/usr/bin/env python3
"""How to write and use an external adapter (no vendoring into agent-bench).

This example creates a minimal adapter in a temp file and loads it via
the fully-qualified path syntax. In practice, the adapter would live in
your own repo.

Run:
    python examples/05_external_adapter.py
"""

import tempfile
import textwrap
from pathlib import Path

# --- Step 1: Write a minimal adapter to a temp file ---

adapter_code = textwrap.dedent("""\
    from pathlib import Path

    _installed = False

    def install():
        \"\"\"Called once by the CLI before build_agent.\"\"\"
        global _installed
        _installed = True
        print("  [adapter] install() called — hooks would go here")

    def build_agent(*, model=None, max_steps=12, timeout=300):
        \"\"\"Return an AgentCallable: (workdir, fixture) -> None.\"\"\"
        print(f"  [adapter] build_agent(model={model})")

        def agent(workdir: Path, fixture):
            print(f"  [agent] running on {fixture.id} in {workdir}")
            # Your real agent logic goes here.

        return agent
""")

with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
    f.write(adapter_code)
    adapter_path = f.name

print(f"Adapter written to: {adapter_path}")
print()

# --- Step 2: Load it via the CLI's resolver ---

from agent_bench.cli import _resolve_adapter

module, attr_name = _resolve_adapter(f"{adapter_path}:build_agent")
print(f"Resolved: module={module.__name__}, attr={attr_name}")
print(f"Has install(): {hasattr(module, 'install')}")
print()

# Call install + build_agent manually (the CLI does this automatically).
if hasattr(module, "install"):
    module.install()

build_agent = getattr(module, attr_name)
agent = build_agent(model="claude-haiku")
print(f"Agent callable: {agent}")
print()

# --- Step 3: The equivalent CLI command would be ---

print("Equivalent CLI command:")
print(f"  python -m agent_bench run --adapter {adapter_path}:build_agent \\")
print(f"      --fixtures fixtures/python_small --only off_by_one")

# Clean up.
Path(adapter_path).unlink()
