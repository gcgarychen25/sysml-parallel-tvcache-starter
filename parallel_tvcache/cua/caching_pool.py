"""HarborPoolClient wrapper that returns CachingHarborSession from create_session."""

from __future__ import annotations

import asyncio
from typing import Any

from parallel_tvcache.cache.inflight import InflightCoordinator
from parallel_tvcache.cua.tvcache_session import CachingHarborSession, StepTimingStats


class CachingHarborPoolClient:
    def __init__(
        self,
        inner: Any,
        *,
        mode: str,
        shared_store: dict[str, dict[str, Any]],
        store_lock: asyncio.Lock,
        stats: StepTimingStats,
        rollout_id_prefix: str = "r",
        inflight: InflightCoordinator | None = None,
    ):
        self.inner = inner
        self.mode = mode
        self._store = shared_store
        self._lock = store_lock
        self.stats = stats
        self._rollout_id_prefix = rollout_id_prefix
        self._rollout_i = 0
        self._inflight = inflight or InflightCoordinator()

    async def create_session(self, application: str, task_id: str):
        session = await self.inner.create_session(application, task_id)
        self._rollout_i += 1
        rid = f"{self._rollout_id_prefix}{self._rollout_i}"
        return CachingHarborSession(
            session,
            task_id=task_id,
            rollout_id=rid,
            mode=self.mode,
            shared_store=self._store,
            store_lock=self._lock,
            stats=self.stats,
            inflight=self._inflight,
        )
