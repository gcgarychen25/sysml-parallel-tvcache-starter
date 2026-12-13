"""In-process Tool Call Graph for CPU GRPO runs.

The object is created once and passed through every epoch. Its ``identity``
does not change, which is the stand-in for leaving ``tvcache-rust`` up.
"""

from __future__ import annotations

import asyncio
import uuid


class InProcessTcg:
    """Exact-prefix cache keyed by ``(task_id, serialized bash path)``."""

    def __init__(self) -> None:
        self.identity = uuid.uuid4().hex
        self._values: dict[tuple[str, tuple[str, ...]], str] = {}
        self._lock = asyncio.Lock()
        self.find_calls = 0
        self.insert_calls = 0

    async def find(self, task_id: str, path: list[str]) -> str | None:
        """Return the cached tool value, or None on a miss."""
        async with self._lock:
            self.find_calls += 1
            return self._values.get((task_id, tuple(path)))

    async def insert(self, task_id: str, path: list[str], value: str) -> None:
        """Store one tool result. Later epochs see the same object."""
        async with self._lock:
            self.insert_calls += 1
            self._values[(task_id, tuple(path))] = value
