"""Warm sandboxes prepared before a training step, off the tool clock.

``WarmShelf`` is the in-process stand-in for ``ForkBank.warm_up``: ``/start``
runs here, and rollouts only pop an already-live sandbox. ``ForkBank`` itself
is used when the Rust TVCache server is up; both expose ``warm_up``.
"""

from __future__ import annotations

import time
from typing import Any, Optional, Type

from tvclient import ForkBank, Sandbox


class WarmShelf:
    """Pre-started sandboxes, ``copies`` per task, filled at the step boundary."""

    def __init__(self, sandbox_cls: Type[Sandbox], copies: int):
        self.sandbox_cls = sandbox_cls
        self.copies = copies
        self.shelf: dict[str, list[Sandbox]] = {}
        self.warm_calls = 0
        self.last_warmup_ms = 0.0

    async def warm_up(self, task_ids: Optional[list[str]] = None, top_k: int = 10) -> None:
        """Start any missing roots. ``top_k`` is accepted so this matches ForkBank."""
        del top_k
        started = time.perf_counter()
        self.warm_calls += 1
        for task_id in task_ids or []:
            bucket = self.shelf.setdefault(task_id, [])
            while len(bucket) < self.copies:
                environment = self.sandbox_cls(task_id)
                await environment.start()
                bucket.append(environment)
        self.last_warmup_ms = (time.perf_counter() - started) * 1000

    def take(self, task_id: str) -> Optional[Sandbox]:
        """Pop one live sandbox, or None when the shelf is empty."""
        bucket = self.shelf.get(task_id) or []
        if not bucket:
            return None
        return bucket.pop()

    def get_forked_env(self, task_name: str, parent_env_id: str) -> Optional[str]:
        """ForkBank-shaped hand-out. Warm roots use the ``root`` parent id."""
        environment = self.take(task_name)
        if environment is None:
            return None
        return environment.get_id()

    async def stop(self) -> None:
        """Stop leftovers. Rollouts stop the sandboxes they took."""
        for bucket in self.shelf.values():
            for environment in bucket:
                await environment.stop()
        self.shelf.clear()


async def warm_step_bank(bank: Any, task_ids: list[str]) -> float:
    """Fill a WarmShelf or a ForkBank and return the warmup milliseconds.

    ForkBank registers tasks and calls ``warm_up()`` with no task list, which
    also pre-forks hot TCG nodes. The TVCache server is not restarted.
    """
    started = time.perf_counter()
    if isinstance(bank, ForkBank):
        for task_id in task_ids:
            bank.register_task(task_id)
        await bank.warm_up()
    else:
        await bank.warm_up(task_ids)
    return (time.perf_counter() - started) * 1000


def attach_fork_bank(executor: Any, bank: Any) -> None:
    """Give one rollout executor the step's warm shelf."""
    if bank is not None and hasattr(executor, "set_fork_bank"):
        executor.set_fork_bank(bank)
