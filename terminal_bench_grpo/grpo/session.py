"""Process-local fork bank for a veRL agent-loop worker.

The TVCache server is started by the job script and is never restarted here.
``ForkBank.warm_up`` runs the first time a worker sees a task, before tool
timing, so ``/start`` stays off the tool clock.
"""

from __future__ import annotations

import os
from typing import Optional

from terminal_bench_grpo.sandbox import ContainerSandbox
from tvclient import ForkBank

_STEP = 0


def note_step_boundary() -> int:
    """Count driver steps. The TCG server is not touched."""
    global _STEP
    _STEP += 1
    return _STEP


def cache_enabled() -> bool:
    """False only when the no-cache arm set ``TB_USE_CACHE=0``."""
    return os.environ.get("TB_USE_CACHE", "1") != "0"


def sandbox_cls() -> type:
    """Container-manager sandbox bound to ``CONTAINER_MGR_URL``."""
    base = os.environ.get("CONTAINER_MGR_URL", "http://127.0.0.1:9901")

    class BoundContainer(ContainerSandbox):
        def __init__(self, task_name: str, env_id: Optional[str] = None):
            super().__init__(task_name, env_id, base_url=base)

    return BoundContainer


class WorkerSession:
    """One ForkBank per worker process, shared by that worker's rollouts."""

    def __init__(self) -> None:
        self.host = os.environ.get("TVCACHE_HOST", "127.0.0.1")
        self.port = int(os.environ.get("TVCACHE_PORT", "7878"))
        self.copies = int(os.environ.get("TB_GROUP_SIZE", "8"))
        self.bank: Optional[ForkBank] = None
        self._warmed: set[str] = set()
        self.use_cache = cache_enabled()

    async def ensure_warm(self, task_id: str) -> float:
        """Warm roots for ``task_id`` once. Later rollouts pay no /start here."""
        if not self.use_cache:
            return 0.0
        if self.bank is None:
            self.bank = ForkBank(
                sandbox_cls(),
                tasks=[task_id],
                warm_roots_per_task=self.copies,
                host=self.host,
                port=self.port,
            )
        else:
            self.bank.register_task(task_id)
        if task_id in self._warmed:
            return 0.0
        import time

        started = time.perf_counter()
        await self.bank.warm_up()
        self._warmed.add(task_id)
        return (time.perf_counter() - started) * 1000

    async def stop(self) -> None:
        """Drop shelved sandboxes. Does not stop tvcache-rust."""
        if self.bank is not None:
            await self.bank.stop()
            self.bank = None
            self._warmed.clear()


_SESSION: Optional[WorkerSession] = None


def get_worker_session() -> WorkerSession:
    """Return the worker's session, creating it on first use."""
    global _SESSION
    if _SESSION is None:
        _SESSION = WorkerSession()
    return _SESSION
