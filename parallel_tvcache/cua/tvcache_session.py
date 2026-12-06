"""TVCache wrapper around G1 HarborSessionHandle.step RPCs.

Timing contract (SysML OSWorld TVCache eval):
  INCLUDE: Harbor ``session.step`` wall time after desktop is ready
           (durable HIT ≈ local; WAIT ≈ join owner; MISS/EXECUTE ≈ GUI RPC).
  EXCLUDE: VM boot, Docker/qcow2 pull, create_session/reset, verifier.

Modes:
  none       — pass-through (no cache)
  sequential — durable exact-prefix store only (no inflight coalesce)
  designA    — Design A HIT / WAIT(inflight) / EXECUTE + durable store
               (``inflight`` counts as reuse hit, matching tool gateway)
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from parallel_tvcache.cache.inflight import InflightCoordinator


@dataclass
class StepEvent:
    task_id: str
    rollout_id: str
    step_index: int
    commands: list[str]
    mode: str
    outcome: str  # miss | hit | inflight | bypass
    rpc_seconds: float
    backend_rpc_seconds: float
    key: str


@dataclass
class StepTimingStats:
    events: list[StepEvent] = field(default_factory=list)

    def add(self, ev: StepEvent) -> None:
        self.events.append(ev)

    def summary(self) -> dict[str, Any]:
        n = len(self.events)
        hits = [e for e in self.events if e.outcome == "hit"]
        inflights = [e for e in self.events if e.outcome == "inflight"]
        misses = [e for e in self.events if e.outcome == "miss"]
        bypass = [e for e in self.events if e.outcome == "bypass"]
        reuse = hits + inflights
        total_rpc = sum(e.rpc_seconds for e in self.events)
        backend_rpc = sum(e.backend_rpc_seconds for e in self.events)
        miss_times = sorted(e.backend_rpc_seconds for e in misses if e.backend_rpc_seconds > 0)
        if not miss_times:
            miss_times = sorted(e.rpc_seconds for e in misses)
        median_miss = miss_times[len(miss_times) // 2] if miss_times else 0.0
        # Avoided executes: durable hits + inflight waiters (Design A reuse).
        counterfactual_backend = backend_rpc + median_miss * len(reuse)
        saved_backend = max(0.0, counterfactual_backend - backend_rpc)
        saved_rate = (saved_backend / counterfactual_backend) if counterfactual_backend > 0 else 0.0
        return {
            "n_steps": n,
            "n_hits": len(hits),
            "n_inflights": len(inflights),
            "n_misses": len(misses),
            "n_bypass": len(bypass),
            "n_reuse": len(reuse),
            "per_call_hit_rate": (len(reuse) / n) if n else 0.0,
            "per_call_durable_hit_rate": (len(hits) / n) if n else 0.0,
            "per_call_inflight_rate": (len(inflights) / n) if n else 0.0,
            "step_rpc_seconds_total": round(total_rpc, 6),
            "backend_rpc_seconds_total": round(backend_rpc, 6),
            "median_miss_rpc_seconds": round(median_miss, 6),
            "counterfactual_backend_rpc_seconds": round(counterfactual_backend, 6),
            "tool_wait_saved_seconds": round(saved_backend, 6),
            "tool_wait_saved_rate": round(saved_rate, 6),
            "note": (
                "backend_rpc = Harbor GUI EXECUTE only; durable HIT≈0; "
                "inflight WAIT counts as reuse (Design A); excludes boot/reset/verify/model"
            ),
        }

    def write_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for e in self.events:
                f.write(
                    json.dumps(
                        {
                            "task_id": e.task_id,
                            "rollout_id": e.rollout_id,
                            "step_index": e.step_index,
                            "commands": e.commands,
                            "mode": e.mode,
                            "outcome": e.outcome,
                            "rpc_seconds": e.rpc_seconds,
                            "backend_rpc_seconds": e.backend_rpc_seconds,
                            "key": e.key,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )


def _key(task_id: str, history: list[tuple[str, ...]], commands: list[str]) -> str:
    payload = {
        "task_id": task_id,
        "history": [list(h) for h in history],
        "commands": list(commands),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _normalize_mode(mode: str) -> str:
    m = (mode or "none").strip().lower()
    if m in {"a", "design_a", "design-a", "designa", "parallel"}:
        return "designa"
    return m


def _copy_response(hit: dict[str, Any]) -> dict[str, Any]:
    out = dict(hit["response"])
    if "screenshot_bytes_raw" in hit:
        out["screenshot_bytes_raw"] = hit["screenshot_bytes_raw"]
    return out


def _store_payload(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "response": {k: v for k, v in res.items() if k != "screenshot_bytes_raw"},
        "screenshot_bytes_raw": res.get("screenshot_bytes_raw"),
    }


class CachingHarborSession:
    """Wraps a HarborSessionHandle; optional TVCache on step()."""

    def __init__(
        self,
        inner: Any,
        *,
        task_id: str,
        rollout_id: str,
        mode: str,
        shared_store: dict[str, dict[str, Any]],
        store_lock: asyncio.Lock,
        stats: StepTimingStats,
        inflight: InflightCoordinator | None = None,
    ):
        self.inner = inner
        self.task_id = task_id
        self.rollout_id = rollout_id
        self.mode = _normalize_mode(mode)
        self._store = shared_store
        self._lock = store_lock
        self.stats = stats
        self._inflight = inflight or InflightCoordinator()
        self._history: list[tuple[str, ...]] = []
        self._step_index = 0
        for name in (
            "session_id",
            "container_id",
            "application",
            "instruction",
            "initial_screenshot_bytes",
            "initial_screenshot_sha256",
            "wait_standby_seconds",
            "reset_seconds",
            "closed",
            "base_url",
            "client",
        ):
            if hasattr(inner, name):
                setattr(self, name, getattr(inner, name))

    async def step(self, commands: list[str], pause: float = 0.5) -> dict[str, Any]:
        cmds = [str(c) for c in commands]
        key = _key(self.task_id, self._history, cmds)
        idx = self._step_index
        self._step_index += 1

        if self.mode == "none":
            t0 = time.perf_counter()
            res = await self.inner.step(cmds, pause=pause)
            dt = time.perf_counter() - t0
            self.stats.add(
                StepEvent(self.task_id, self.rollout_id, idx, cmds, self.mode, "bypass", dt, dt, key)
            )
            self._history.append(tuple(cmds))
            return res

        if self.mode == "sequential":
            return await self._step_sequential(cmds, pause, key, idx)

        if self.mode == "designa":
            return await self._step_design_a(cmds, pause, key, idx)

        raise ValueError(f"unsupported cua cache mode: {self.mode}")

    async def _step_sequential(
        self, cmds: list[str], pause: float, key: str, idx: int
    ) -> dict[str, Any]:
        async with self._lock:
            hit = self._store.get(key)
            if hit is not None:
                out = _copy_response(hit)
                self.stats.add(
                    StepEvent(
                        self.task_id, self.rollout_id, idx, cmds, self.mode, "hit", 0.0, 0.0, key
                    )
                )
                self._history.append(tuple(cmds))
                return out

        t0 = time.perf_counter()
        res = await self.inner.step(cmds, pause=pause)
        dt = time.perf_counter() - t0
        async with self._lock:
            if key not in self._store:
                self._store[key] = _store_payload(res)
        self.stats.add(
            StepEvent(self.task_id, self.rollout_id, idx, cmds, self.mode, "miss", dt, dt, key)
        )
        self._history.append(tuple(cmds))
        return res

    async def _step_design_a(
        self, cmds: list[str], pause: float, key: str, idx: int
    ) -> dict[str, Any]:
        # Durable HIT
        async with self._lock:
            hit = self._store.get(key)
            if hit is not None:
                out = _copy_response(hit)
                self.stats.add(
                    StepEvent(
                        self.task_id, self.rollout_id, idx, cmds, self.mode, "hit", 0.0, 0.0, key
                    )
                )
                self._history.append(tuple(cmds))
                return out

        leader, fut = await self._inflight.claim(key)
        if not leader:
            t0 = time.perf_counter()
            stored = await fut
            dt = time.perf_counter() - t0
            out = _copy_response(stored)
            self.stats.add(
                StepEvent(
                    self.task_id,
                    self.rollout_id,
                    idx,
                    cmds,
                    self.mode,
                    "inflight",
                    dt,
                    0.0,
                    key,
                )
            )
            self._history.append(tuple(cmds))
            return out

        # EXECUTE owner
        try:
            t0 = time.perf_counter()
            res = await self.inner.step(cmds, pause=pause)
            dt = time.perf_counter() - t0
            stored = _store_payload(res)
            async with self._lock:
                self._store[key] = stored
            await self._inflight.complete(key, fut, stored)
            self.stats.add(
                StepEvent(
                    self.task_id, self.rollout_id, idx, cmds, self.mode, "miss", dt, dt, key
                )
            )
            self._history.append(tuple(cmds))
            return res
        except BaseException as exc:
            await self._inflight.fail(key, fut, exc)
            raise

    async def verify_and_close(self) -> dict[str, Any]:
        return await self.inner.verify_and_close()

    async def abort(self) -> None:
        return await self.inner.abort()
