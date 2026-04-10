import json
import sys
from pathlib import Path

from agent_bench.instrumentation.bootstrap import main as bootstrap_main
from agent_bench.instrumentation.core import apply_patch_specs, read_trace_events


def test_runtime_patch_records_trace(tmp_path: Path) -> None:
    module_path = tmp_path / "dummy_agent_module.py"
    module_path.write_text(
        "def call_model():\n"
        "    return {'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import dummy_agent_module  # type: ignore

        trace_file = tmp_path / "trace.jsonl"
        handles = apply_patch_specs(
            [
                {
                    "target": "dummy_agent_module:call_model",
                    "name": "llm_call",
                    "event_type": "llm",
                    "usage_extractor": "generic_dict",
                }
            ],
            trace_file=trace_file,
        )
        try:
            result = dummy_agent_module.call_model()
        finally:
            for handle in reversed(handles):
                handle.restore()

        assert result["usage"]["total_tokens"] == 15
        events = read_trace_events(trace_file)
        assert len(events) == 1
        assert events[0]["name"] == "llm_call"
        assert events[0]["event_type"] == "llm"
        assert events[0]["usage"]["total_tokens"] == 15
    finally:
        sys.path.remove(str(tmp_path))


def test_bootstrap_runs_module_under_trace_patches(tmp_path: Path) -> None:
    helper_path = tmp_path / "bootstrap_helper.py"
    helper_path.write_text(
        "def call_model():\n"
        "    return {'usage': {'prompt_tokens': 7, 'completion_tokens': 3, 'total_tokens': 10}}\n",
        encoding="utf-8",
    )
    module_path = tmp_path / "bootstrap_entry.py"
    module_path.write_text(
        "from bootstrap_helper import call_model\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    call_model()\n",
        encoding="utf-8",
    )
    patch_config = tmp_path / "patches.json"
    patch_config.write_text(
        json.dumps(
            {
                "patches": [
                    {
                        "target": "bootstrap_helper:call_model",
                        "name": "llm_call",
                        "event_type": "llm",
                        "usage_extractor": "generic_dict",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    trace_file = tmp_path / "trace.jsonl"

    sys.path.insert(0, str(tmp_path))
    try:
        exit_code = bootstrap_main(
            [
                "--trace-file",
                str(trace_file),
                "--patch-config",
                str(patch_config),
                "--module",
                "bootstrap_entry",
            ]
        )
    finally:
        sys.path.remove(str(tmp_path))

    assert exit_code == 0
    events = read_trace_events(trace_file)
    assert len(events) == 1
    assert events[0]["usage"]["total_tokens"] == 10
