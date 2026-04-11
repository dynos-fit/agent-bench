"""Decorator and runtime patch utilities for non-invasive benchmarking."""

from agent_bench.instrumentation.core import (
    PatchHandle,
    apply_patch_specs,
    load_patch_specs,
    read_trace_events,
    traced,
)

__all__ = [
    "PatchHandle",
    "apply_patch_specs",
    "load_patch_specs",
    "read_trace_events",
    "traced",
]
