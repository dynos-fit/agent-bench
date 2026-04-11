"""Regression tests for agent_bench.cli._cmd_run adapter lifecycle and flags.

Covers task-20260411-001 acceptance criteria:
  - C14 (sentinel: install() runs before build_agent())
  - C15 (end-to-end: --module + --patch-config captures events)
  - C9 (zero-event warning for example_adapter, including negative coverage)
  - master-plan §3.2 (parser shape for --module/--script/target_args)

TDD-first: all four tests are RED on the current main and turn GREEN after
Worker A's seg-a1..a4 land.
"""

from __future__ import annotations

import importlib
import json
import sys
import uuid
from pathlib import Path
import pytest

from agent_bench import cli


# ---------------------------------------------------------------------------
# Shared helpers (module-level; honor plan.md sca-2 isolation fix)
# ---------------------------------------------------------------------------


def _write_sentinel_adapter(tmp_path: Path, name: str) -> Path:
    """Write a throwaway adapter module used by both Test 1 and Test 4.

    Each call must use its OWN tmp_path and a UNIQUE name. The written module
    exposes an install() hook that flips a module-level sentinel, and a
    build_agent() hook that asserts the sentinel was already flipped — so if
    the CLI invokes build_agent before install, the assertion fires and the
    call propagates out of cli.main.
    """
    adapter_path = tmp_path / f"{name}.py"
    adapter_path.write_text(
        "_INSTALL_CALLED = False\n"
        "\n"
        "def install():\n"
        "    global _INSTALL_CALLED\n"
        "    _INSTALL_CALLED = True\n"
        "\n"
        "def build_agent(*, model=None, max_steps=12, timeout=300):\n"
        "    assert _INSTALL_CALLED is True, "
        "'install() must run before build_agent()'\n"
        "    def _agent(workdir, fixture):\n"
        "        return None\n"
        "    return _agent\n",
        encoding="utf-8",
    )
    return adapter_path


def _load_module_from_path(name: str, path: Path):
    """Load a .py file as a fresh module under the given name."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_failred_fixture(fixtures_root: Path, fixture_id: str = "fx1") -> Path:
    """Inline synthetic fail-red fixture (pattern from test_instrumentation.py:397-420).

    We deliberately DO NOT import from tests.test_instrumentation — this is an
    independent inline copy so the new file has zero cross-test imports.
    """
    fixture_dir = fixtures_root / fixture_id
    bugged = fixture_dir / "bugged"
    bugged.mkdir(parents=True, exist_ok=True)
    (bugged / "answer.py").write_text("VALUE = 0\n", encoding="utf-8")
    (bugged / "test_answer.py").write_text(
        "from answer import VALUE\n\n"
        "def test_value():\n"
        "    assert VALUE == 1\n",
        encoding="utf-8",
    )
    fixture_json = {
        "id": fixture_id,
        "name": fixture_id,
        "category": "logic-error",
        "severity": "low",
        "difficulty": "easy",
        "description": "VALUE should be 1",
        "scope": {
            "allowed_files": ["answer.py"],
            "forbidden_files": ["test_answer.py"],
        },
        "test_command": [sys.executable, "-m", "pytest", "test_answer.py", "-q"],
    }
    (fixture_dir / "fixture.json").write_text(
        json.dumps(fixture_json), encoding="utf-8"
    )
    return fixtures_root


# ---------------------------------------------------------------------------
# Test 1 — C14 + master §3.3
# ---------------------------------------------------------------------------


def test_cmd_run_calls_install_before_build_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI must call adapter.install() BEFORE adapter.build_agent().

    Strategy: intercept cli.importlib.import_module so the CLI's adapter
    lookup returns a sentinel module loaded from tmp_path. The sentinel's
    build_agent() asserts install() already ran. If the order is wrong, the
    assertion fires inside _cmd_run and propagates out.
    """
    uid = uuid.uuid4().hex[:8]
    sentinel_name = f"_sentinel_adapter_{uid}"
    adapter_mod_dot_name = f"agent_bench.adapters.{sentinel_name}"

    adapter_path = _write_sentinel_adapter(tmp_path, sentinel_name)

    # Build synthetic fail-red fixture (so FixtureRunner proceeds past its
    # fixture_broken:tests_already_pass guard).
    fixtures_root = tmp_path / "fixtures"
    _make_failred_fixture(fixtures_root, "fx1")

    real_import_module = importlib.import_module
    loaded: dict = {}

    def fake_import(modname: str, *args, **kwargs):
        if modname == adapter_mod_dot_name:
            if adapter_mod_dot_name not in loaded:
                loaded[adapter_mod_dot_name] = _load_module_from_path(
                    adapter_mod_dot_name, adapter_path
                )
            return loaded[adapter_mod_dot_name]
        return real_import_module(modname, *args, **kwargs)

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)

    try:
        # Call the CLI. Whether the run succeeds or fails on the fixture test
        # outcome is irrelevant — the only failure we care about is an
        # AssertionError from the sentinel's build_agent() firing, which
        # would bubble out as an exception here.
        cli.main(
            [
                "run",
                "--adapter",
                sentinel_name,
                "--fixtures",
                str(fixtures_root),
                "--output",
                str(tmp_path / "reports"),
                "--only",
                "fx1",
            ]
        )

        # Affirmatively verify install() was observed by the adapter module.
        adapter_mod = loaded[adapter_mod_dot_name]
        assert getattr(adapter_mod, "_INSTALL_CALLED", False) is True, (
            "adapter.install() was never called by _cmd_run"
        )
    finally:
        sys.modules.pop(adapter_mod_dot_name, None)


# ---------------------------------------------------------------------------
# Test 2 — C15 + master §3.1 + §3.5
# ---------------------------------------------------------------------------


def test_cmd_run_with_module_and_patch_config_captures_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: --module + --patch-config via the CLI must capture events.

    Uses a cross-module pattern that mirrors real-world adapter usage: a
    sibling ``llm_client_<uid>`` module exposes ``fake_llm_call``, and the
    target module ``target_pkg_<uid>`` imports it and calls it from its
    ``__main__`` block. The patch config targets the sibling module. This is
    the natural shape for agent-bench: adapters patch functions in
    dependencies (external SDKs), not functions in the target's own source.
    When ``runpy.run_module`` re-executes the target in a fresh namespace,
    the target's ``import llm_client_<uid>`` goes through ``sys.modules`` and
    resolves to the already-patched module, so the traced wrapper fires.

    Writes the sibling + target + matching patch config JSON + a synthetic
    fail-red fixture. Invokes cli.main() through the runpy path, reads the
    produced run.json, and asserts that at least one result row has non-zero
    steps or total_tokens — proving the runpy path drove the patched
    fake_llm_call and BenchmarkSession captured the event.
    """
    uid = uuid.uuid4().hex[:8]
    client_name = f"llm_client_{uid}"
    target_name = f"target_pkg_{uid}"

    # Sibling module — this is what --patch-config targets. apply_patch_specs
    # rewrites llm_client_<uid>.fake_llm_call to a traced wrapper on the
    # cached sys.modules entry. runpy never re-executes this module, so the
    # rewrite survives.
    client_path = tmp_path / f"{client_name}.py"
    client_path.write_text(
        "class _R:\n"
        "    def __init__(self):\n"
        "        self.input_tokens = 5\n"
        "        self.output_tokens = 3\n"
        "        self.content = 'captured'\n"
        "\n"
        "def fake_llm_call(prompt='hi'):\n"
        "    return _R()\n",
        encoding="utf-8",
    )

    # Target module — run under runpy.run_module. Imports the sibling and
    # calls it from __main__. The qualified `client.fake_llm_call(...)` lookup
    # resolves to sys.modules[client_name].fake_llm_call at call time, which
    # is the patched wrapper.
    target_path = tmp_path / f"{target_name}.py"
    target_path.write_text(
        f"import {client_name} as client\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    client.fake_llm_call(prompt='e2e')\n",
        encoding="utf-8",
    )

    patch_config_path = tmp_path / "patch_config.json"
    patch_config_path.write_text(
        json.dumps(
            [
                {
                    "target": f"{client_name}:fake_llm_call",
                    "name": "llm_call",
                    "event_type": "llm",
                    "usage_extractor": "anthropic",
                }
            ]
        ),
        encoding="utf-8",
    )

    fixtures_root = tmp_path / "fixtures"
    _make_failred_fixture(fixtures_root, "fx1")

    # Put tmp_path on sys.path so `import llm_client_<uid>` and
    # `runpy.run_module(target_name)` can both find the modules.
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        rc = cli.main(
            [
                "run",
                "--adapter",
                "example_adapter",
                "--module",
                target_name,
                "--patch-config",
                str(patch_config_path),
                "--fixtures",
                str(fixtures_root),
                "--output",
                str(tmp_path / "reports"),
                "--only",
                "fx1",
            ]
        )

        # The CLI return code may be non-zero (fixture test still fails —
        # the runpy target does not actually fix answer.py). What matters
        # is the run.json content.
        assert rc is not None

        run_json_paths = list((tmp_path / "reports").glob("**/run.json"))
        assert run_json_paths, (
            f"no run.json produced under {tmp_path / 'reports'}"
        )
        payload = json.loads(run_json_paths[0].read_text(encoding="utf-8"))
        results = payload.get("results") or []
        assert results, "run.json has no results rows"

        captured = any(
            (row.get("steps") or 0) > 0 or (row.get("total_tokens") or 0) > 0
            for row in results
        )
        assert captured, (
            "no result row reported non-zero steps or total_tokens; "
            "runpy path did not drive the patched fake_llm_call"
        )
    finally:
        sys.modules.pop(target_name, None)
        sys.modules.pop(client_name, None)


# ---------------------------------------------------------------------------
# Test 3 — master §3.2 (parser shape)
# ---------------------------------------------------------------------------


def test_run_parser_accepts_module_script_and_target_args() -> None:
    """build_parser() must expose --module, --script, and target_args.

    Pure parser-shape test: no cli.main invocation.
    """
    parser = cli.build_parser()

    args = parser.parse_args(
        [
            "run",
            "--adapter",
            "example_adapter",
            "--module",
            "my_agent",
            "--",
            "--flag",
            "x",
        ]
    )
    assert args.command == "run"
    assert args.adapter == "example_adapter"
    assert args.module == "my_agent"
    assert args.script == ""
    # Parser preserves the leading `--`; _cmd_run strips at runtime.
    assert "--flag" in list(args.target_args)
    assert "x" in list(args.target_args)

    # Defaults when neither --module/--script/target_args is supplied.
    defaults = parser.parse_args(["run", "--adapter", "example_adapter"])
    assert defaults.module == ""
    assert defaults.script == ""
    assert list(defaults.target_args) == []


# ---------------------------------------------------------------------------
# Test 4 — C9 negative coverage + master §3.4
# ---------------------------------------------------------------------------


def test_example_adapter_zero_event_warning_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The zero-event warning must fire iff adapter=example_adapter AND no --patch-config.

    Positive: warning emitted to stderr.
    Negative A: --patch-config supplied → no warning.
    Negative B: different adapter (own sentinel) → no warning.
    """
    fixtures_root = tmp_path / "fixtures"
    _make_failred_fixture(fixtures_root, "fx1")

    def _run_with_example(extra: list[str]) -> str:
        cli.main(
            [
                "run",
                "--adapter",
                "example_adapter",
                "--fixtures",
                str(fixtures_root),
                "--output",
                str(tmp_path / f"reports_{uuid.uuid4().hex[:6]}"),
                "--only",
                "fx1",
                *extra,
            ]
        )
        return capsys.readouterr().err

    # -- Positive: warning must fire.
    stderr_pos = _run_with_example([])
    warning_lines = [
        line
        for line in stderr_pos.splitlines()
        if line.startswith("warning:")
        and "example_adapter" in line
        and "zero events" in line
    ]
    assert len(warning_lines) == 1, (
        f"expected exactly one warning line, got stderr={stderr_pos!r}"
    )

    # -- Negative A: non-empty --patch-config suppresses the warning.
    valid_pc = tmp_path / "patch_config_empty.json"
    valid_pc.write_text("[]", encoding="utf-8")
    stderr_neg_a = _run_with_example(["--patch-config", str(valid_pc)])
    assert not any(
        line.startswith("warning:")
        and "example_adapter" in line
        and "zero events" in line
        for line in stderr_neg_a.splitlines()
    ), f"warning should NOT fire when --patch-config is set, got stderr={stderr_neg_a!r}"

    # -- Negative B: different adapter (own sentinel inside Test 4's tmp_path;
    #    do NOT reference Test 1's sentinel — honor plan.md sca-2 fix).
    uid = uuid.uuid4().hex[:8]
    sentinel_name = f"_sentinel_{uid}"
    adapter_mod_dot_name = f"agent_bench.adapters.{sentinel_name}"
    adapter_path = _write_sentinel_adapter(tmp_path, sentinel_name)

    real_import_module = importlib.import_module

    def fake_import(modname: str, *args, **kwargs):
        if modname == adapter_mod_dot_name:
            return _load_module_from_path(adapter_mod_dot_name, adapter_path)
        return real_import_module(modname, *args, **kwargs)

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)

    try:
        cli.main(
            [
                "run",
                "--adapter",
                sentinel_name,
                "--fixtures",
                str(fixtures_root),
                "--output",
                str(tmp_path / f"reports_{uuid.uuid4().hex[:6]}"),
                "--only",
                "fx1",
            ]
        )
        stderr_neg_b = capsys.readouterr().err
        assert not any(
            line.startswith("warning:")
            and "example_adapter" in line
            and "zero events" in line
            for line in stderr_neg_b.splitlines()
        ), (
            f"warning should NOT fire for non-example_adapter, "
            f"got stderr={stderr_neg_b!r}"
        )
    finally:
        sys.modules.pop(adapter_mod_dot_name, None)
