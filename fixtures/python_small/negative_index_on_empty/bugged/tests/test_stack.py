import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from stack import Stack  # noqa: E402


def test_peek_empty_returns_none():
    assert Stack().peek() is None


def test_peek_top_does_not_remove():
    s = Stack()
    s.push(1)
    s.push(2)
    assert s.peek() == 2
    assert len(s) == 2


def test_pop_empty_returns_none():
    assert Stack().pop() is None


def test_push_then_pop():
    s = Stack()
    s.push(7)
    assert s.pop() == 7
    assert s.peek() is None
