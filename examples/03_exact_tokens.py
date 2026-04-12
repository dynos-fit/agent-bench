#!/usr/bin/env python3
"""Exact token reporting instead of estimation.

Shows two ways to get exact token counts into events:
1. usage_from on @trace_llm (extracts from the response object)
2. Explicit kwargs on record_llm_call

Run:
    python examples/03_exact_tokens.py
"""

from agent_bench import BenchmarkSession, trace_llm, record_llm_call


# --- Way 1: usage_from on the decorator ---

class FakeResponse:
    """Simulates an SDK response with token usage."""
    def __init__(self, text, input_tokens, output_tokens):
        self.text = text
        self.usage = type("Usage", (), {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        })()


@trace_llm(
    response_from=lambda a, k, r: r.text,
    usage_from=lambda a, k, r: {
        "prompt_tokens": r.usage.input_tokens,
        "completion_tokens": r.usage.output_tokens,
    },
)
def call_with_usage(prompt: str) -> FakeResponse:
    """Fake LLM that returns a response with usage info."""
    return FakeResponse(text="Fixed!", input_tokens=42, output_tokens=15)


# --- Way 2: explicit kwargs on record_llm_call ---

with BenchmarkSession(task_id="exact-tokens-demo") as session:
    # Decorator path — usage_from extracts exact tokens from the response.
    call_with_usage("Fix the bug")

    # Manual path — pass exact tokens directly.
    record_llm_call(
        prompt="What about edge cases?",
        response="All covered.",
        prompt_tokens=30,
        completion_tokens=10,
    )

print("Events with token sources:")
for i, ev in enumerate(session.llm_calls):
    print(f"  Call {i+1}: {ev.input_tokens} in + {ev.output_tokens} out "
          f"(source: {ev.token_source})")
