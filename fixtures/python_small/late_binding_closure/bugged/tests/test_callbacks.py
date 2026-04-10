import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from callbacks import make_handlers  # noqa: E402


def test_each_handler_returns_its_own_action():
    handlers = make_handlers(["start", "stop", "reset"])
    assert handlers[0]() == "start"
    assert handlers[1]() == "stop"
    assert handlers[2]() == "reset"


def test_empty_list_returns_no_handlers():
    assert make_handlers([]) == []


def test_single_action():
    h = make_handlers(["only"])
    assert len(h) == 1
    assert h[0]() == "only"
