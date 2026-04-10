"""Stack implementation used by tests."""

from __future__ import annotations


class Stack:
    def __init__(self) -> None:
        self._items: list[int] = []

    def push(self, value: int) -> None:
        self._items.append(value)

    def pop(self) -> int | None:
        if not self._items:
            return None
        return self._items.pop()

    def peek(self) -> int | None:
        # BUG: raises IndexError when the stack is empty. The contract says
        # peek() should return None on empty, matching pop().
        return self._items[-1]

    def __len__(self) -> int:
        return len(self._items)
