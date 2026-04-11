"""Thin runpy wrapper: only manages ``sys.argv`` save/restore — caller handles SystemExit/BaseException."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def run_target(
    module: str | None,
    script: str | None,
    target_argv: list[str],
) -> None:
    """Run a module or script via runpy with a swapped-in ``sys.argv``.

    The caller is responsible for enforcing ``module XOR script``; this helper
    does not validate. It does not catch ``SystemExit`` or any other exception —
    callers decide how to translate SystemExit into an exit code and how to
    handle arbitrary errors. The sole responsibility here is saving and
    restoring ``sys.argv`` around the runpy invocation.
    """
    original_argv = sys.argv[:]
    try:
        if module:
            sys.argv = [module, *target_argv]
            runpy.run_module(module, run_name="__main__")
        elif script:
            resolved = str(Path(script).resolve())
            sys.argv = [resolved, *target_argv]
            runpy.run_path(resolved, run_name="__main__")
        else:
            raise ValueError("run_target requires exactly one of module or script")
    finally:
        sys.argv = original_argv
